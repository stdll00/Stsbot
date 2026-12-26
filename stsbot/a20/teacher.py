"""Collect action distributions from Apotheosis pi3c10. No teacher needed for training or play."""

import hashlib
import importlib.util
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sts_env import train_seed

from .characters import DEFAULT, PROFILES
from .environment import CONFIG, Runs

REVISION = "df4348f0e94eaafabfbe32b413aed5c700b8daee"
BASE = f"https://raw.githubusercontent.com/StS-Apotheosis/Apotheosis/{REVISION}"
FILES = {
    "LICENSE": "c6bfb282ce6b8eb2a5b97f9a3f8571616896b895a12344c17987d5139bdbad36",
    "NOTICE.md": "c66e942881ba8c32b00e93453dd05391293a0407611a7798da6dfd24cb9cf42c",
    "python/sts_bridge/net.py": "6a15f4a550a56b2bd98f4931faadb37d2892085bfac96fd14f4bcc2de27b1181",
}
MODEL_HASHES = {
    "pi3c10": {
        "agent.json": "226ba17115712bf5419be34117cd9790858f21f42f86ebe576f33b794f029cfd",
        "agent.npz": "c2013b6a9f78f9ae303b4f5d781064c20a7915caa0cbe88c8f6d22eff7f91a65",
    }
}


def _download(name):
    """Retry transient errors when several CI shards fetch the same pinned files."""
    for delay in (2, 4, 8, 16, None):
        try:
            with urllib.request.urlopen(f"{BASE}/{name}", timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if delay is None or exc.code not in (502, 503, 504):
                raise
            exc.close()
            time.sleep(delay)


def prepare(root: Path, character=DEFAULT):
    model_dir = PROFILES[character].teacher_dir()
    hashes = MODEL_HASHES[PROFILES[character].teacher]
    files = {**FILES, **{(model_dir / name).as_posix(): digest for name, digest in hashes.items()}}
    for name, expected in files.items():
        path = root / name
        data = path.read_bytes() if path.is_file() else _download(name)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Apotheosis SHA-256 mismatch for {name}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    spec = json.loads((root / model_dir / "agent.json").read_text())
    PROFILES[character].check(spec["env_config"]["sts"])


def network_module(root):
    spec = importlib.util.spec_from_file_location(
        "apotheosis_net", root / "python/sts_bridge/net.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load(root, character=DEFAULT):
    global net, greedy
    module = network_module(root)
    net = module.Net.load(root / PROFILES[character].teacher_dir())
    greedy = module.greedy_action


def _collect(task):
    seed, path, character = task
    if path.is_file():
        with np.load(path) as prior:
            PROFILES[character].check(prior)
            if int(prior["seed"]) != seed or str(prior["revision"]) != REVISION:
                raise ValueError(f"Incompatible existing demonstration {path}")
            return len(prior["actions"]), int(prior["heart_killed"])

    game = Runs(1, seed, [seed], character)
    actions, targets = [], []
    for _ in range(CONFIG["decision_cap"]):
        obs = {k: v[0] for k, v in game.observe().items()}
        logits = net.logits(obs, obs["mask"])
        action = greedy(logits)
        actions.append(action)
        targets.append(logits)
        if game.step([action])["terminated"][0]:
            break
    else:
        raise RuntimeError(f"Teacher exceeded decision cap for {seed}")
    result = game.result(0)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(
            f,
            revision=REVISION,
            character=character,
            seed=seed,
            actions=np.asarray(actions, dtype=np.uint8),
            logits=np.stack(targets),
            **result,
        )
    Path(f.name).replace(path)
    return len(actions), result["heart_killed"]


def collect(root, output, seed, episodes, workers, character=DEFAULT):
    prepare(root, character)
    output.mkdir(parents=True, exist_ok=True)
    tasks = [(train_seed(seed, 0, i), output / f"{i:06d}.npz", character) for i in range(episodes)]
    steps = wins = 0
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_load, initargs=(root, character)
    ) as pool:
        for i, (n, killed) in enumerate(pool.map(_collect, tasks), 1):
            steps += n
            wins += killed
            print(
                f"teacher: {i}/{episodes} runs, {steps} decisions, {wins} Heart kills", flush=True
            )
