"""Bundle the input encoder and the single-episode simulator for seed analysis."""

import hashlib
import inspect
import json
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from scripts import combat_demo as demo
from scripts.run_demo import option, run_state
from stsbot.a20 import heart
from stsbot.a20.teacher import REVISION

BRIDGE = Path("scripts/browser")
ARCHIVE = "0377ab0655b57888b5b1c455ec54d98ae1f4a7edecb486eb2212a91d14b2b1f2"


def build_engine(out):
    archive = Path("runs/sts-src.tar.gz")
    if not archive.exists():
        urllib.request.urlretrieve(
            f"https://codeload.github.com/StS-Apotheosis/Apotheosis/tar.gz/{REVISION}", archive
        )
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Unexpected simulator archive")
    src = Path("runs/sts-src")
    with tarfile.open(archive) as tar:
        for member in tar:
            _, _, relative = member.name.partition("/")
            if relative.startswith("crates/") or relative in ("Cargo.toml", "Cargo.lock"):
                member.name = relative
                tar.extract(member, src, filter="data")
    crate = src / "crates/stsbot-demo"
    (crate / "src").mkdir(parents=True, exist_ok=True)
    shutil.copy(BRIDGE / "Cargo.toml", crate)
    shutil.copy(BRIDGE / "lib.rs", crate / "src")
    target = "wasm32-unknown-unknown"
    env = {
        **os.environ,
        "CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS": "-C link-arg=-zstack-size=16777216",
    }
    subprocess.run(
        ["cargo", "build", "--target", target, "--release", "-p", "stsbot-demo"],
        cwd=src,
        env=env,
        check=True,
    )
    shutil.copy(
        Path(env.get("CARGO_TARGET_DIR", src / "target")) / target / "release/stsbot_demo.wasm",
        out / "engine.wasm",
    )


def bundle_encoder(root, out):
    model = root / "models/pi3c10"
    cfg = json.loads((model / "agent.json").read_text(encoding="utf8"))
    # Only input features go through numpy. All the transformer layers run in ONNX.
    cfg["model"].update(layers=0, w_tower=0)
    with np.load(model / "agent.npz") as params:
        arrays = {k: params[k] for k in params if not k.startswith(("trunk.blocks.", "w_tower."))}
    np.savez(out / "encoder.npz", **arrays)
    g = demo.Runs(1, 1, [1])
    schema = g.schema
    meta = {
        "cfg": cfg,
        "groups": heart.model.groups.tolist(),
        "v": demo.V,
        "verb": demo.VERB.tolist(),
        "source": demo.SOURCE.tolist(),
        "target": demo.LAYOUT["tgt_row"].tolist(),
        "enums": schema.enums,
        "columns": {k: [c.name for c in v.columns] for k, v in schema.tables.items()},
        "tables": [(k, a.dtype.str, a.shape) for k, a in demo.snapshot(g).items()],
    }
    (out / "encoder.json").write_text(json.dumps(meta), encoding="utf8")
    shutil.copyfile(root / "python/sts_bridge/net.py", out / "net.py")
    source = "\n".join(
        inspect.getsource(fn)
        for fn in (demo.card, demo.move, demo.powers, demo.describe, demo.features, option, run_state)
    )
    (out / "trace.py").write_text(
        source + "\n" + (BRIDGE / "trace.py").read_text(encoding="utf8"), encoding="utf8"
    )
