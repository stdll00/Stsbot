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
from textwrap import indent

import numpy as np

from scripts import combat_demo as demo
from scripts.model_versions import (
    ACT3_VALUE,
    ALTERNATE,
    CITY_VALUES,
    DOUBLE_VALUES,
    LATE_VALUE,
    MODELS,
    SILENT_VALUE,
    V1_7_MODELS,
    WATCHER_RETRAINED,
    check_versions,
    comparison_examples,
)
from scripts.run_demo import option, run_state
from stsbot.a20 import (
    approach,
    build,
    heart,
    heart_patterns,
    itinerary,
    pattern_distance,
    pattern_policy,
    silent_assist,
    silent_engines,
    silent_guide,
    student,
)
from stsbot.a20.box_plan import BoxPlan
from stsbot.a20.combat_value import TurnFeatures
from stsbot.a20.cycles import EscapePlanGuard
from stsbot.a20.deck_power import DeckPower
from stsbot.a20.forecast import FightFeatures
from stsbot.a20.keys import KeyGuard
from stsbot.a20.refinement import EncounterFeatures
from stsbot.a20.stance_plan import StancePlan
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


def offer_source():
    """Give each feature encoder its own scope, as in the native modules."""
    deck = [
        f"FAMILIES = {build.FAMILIES!r}",
        *map(
            inspect.getsource,
            (build.context, build.features, build.design, build.strength, build.preserve),
        ),
        "return design, preserve",
    ]
    offers = [
        "from collections import Counter",
        f"BOSSES = {build.BOSSES!r}",
        f"OPTIONS = {approach.OPTIONS!r}",
        f"FIRES = {approach.FIRES!r}",
        "def deck_model():",
        indent("\n".join(deck), "    "),
        "design, preserve = deck_model()",
        *map(
            inspect.getsource, (build.DeckView, approach.features, approach.choose, approach.Offers)
        ),
        "return Offers(schema, fields)",
    ]
    return "def make_offers(schema, fields):\n" + indent("\n".join(offers), "    ")


def guide_source():
    """Keep the PC and browser route, card and campfire decisions in sync."""
    return [
        "import json",
        "from dataclasses import asdict, dataclass",
        f"COLUMNS = {itinerary.COLUMNS!r}",
        inspect.getsource(itinerary.MapChoices),
        inspect.getsource(itinerary.features),
        inspect.getsource(itinerary.choose),
        "route_move = choose",
        offer_source(),
        *(
            f"{name} = {getattr(silent_guide, name)!r}"
            for name in ("EARLY", "POISON", "DISCARD", "UPGRADES")
        ),
        inspect.getsource(silent_guide.stage),
        inspect.getsource(silent_guide.confident),
        inspect.getsource(silent_guide.draft_features),
        inspect.getsource(silent_guide.Options),
        inspect.getsource(silent_guide.SilentGuide),
        inspect.getsource(silent_guide.reward_value),
    ]


def silent_source():
    """Export only the NumPy decisions. Keep the two feature functions in separate scopes."""
    engines = [
        *(
            f"{k} = {getattr(silent_engines, k)!r}"
            for k in ("COPIES", "IMAGE", "WRAITH", "CATALYST")
        ),
        *(
            inspect.getsource(getattr(silent_engines, k))
            for k in ("count", "alternative", "change", "SilentEngines", "features", "accept")
        ),
        "return SilentEngines, accept",
    ]
    patterns = [
        "from collections import Counter",
        *map(
            inspect.getsource,
            (
                heart_patterns.evaluate,
                heart_patterns.rank,
                pattern_distance.gaps,
                pattern_distance.progress,
                pattern_policy.completions,
                pattern_policy.PatternOffers,
                pattern_policy.features,
                pattern_policy.accepts,
            ),
        ),
        "def engines():",
        indent("\n".join(engines), "    "),
        "return PatternOffers, accepts, *engines()",
    ]
    return [
        "def pattern_rules():",
        indent("\n".join(patterns), "    "),
        "PatternOffers, accepts, SilentEngines, accept = pattern_rules()",
        *(
            f"{k} = {getattr(silent_assist, k)!r}"
            for k in ("EVENTS", "CURSES", "SEVERE", "IRON_EVENTS")
        ),
        inspect.getsource(silent_assist.SilentAssist),
    ]


def bundle_students(out, *, search_source=BRIDGE / "search.py", policy_source=BRIDGE / "policy.py"):
    """Reuse the training encoder, with its single torch conversion left as numpy."""
    layout = student.layout
    source = inspect.getsource(student.Encoder)
    conversion = "return Choices(*map(torch.from_numpy, (globals_, moves, ids, actions)))"
    if conversion not in source:
        raise ValueError("Update the browser encoder for the new Choices format")
    header = [
        "import numpy as np",
        "from types import SimpleNamespace",
        "DEFAULT = 'ironclad'",
        f"TABLES = {student.TABLES!r}",
        f"VOCABS = {student.VOCABS!r}",
        "OFFSETS = np.cumsum((0, *VOCABS[:-1]))",
        "LAYOUT = {}",
    ]
    for key in ("verb", "src_table", "src_row", "tgt_row"):
        header.append(f"LAYOUT[{key!r}] = np.array({student.LAYOUT[key].tolist()!r})")
    for key in ("PLAY_BASE", "USE_POTION_BASE", "FREE_KILL_WORD_BITS", "ACTION_COUNT"):
        header.append(f"{key} = {int(getattr(layout, key))}")
    header += [
        inspect.getsource(layout.free_kill_mask),
        f"layout = SimpleNamespace(VERBS={layout.VERBS!r}, free_kill_mask=free_kill_mask)",
        inspect.getsource(student.TacticalFeatures),
        inspect.getsource(FightFeatures),
        inspect.getsource(TurnFeatures),
        inspect.getsource(EscapePlanGuard),
        *(
            [
                inspect.getsource(DeckPower),
                inspect.getsource(StancePlan),
                inspect.getsource(BoxPlan),
            ]
            if search_source == BRIDGE / "search.py"
            else []
        ),
        inspect.getsource(EncounterFeatures),
        inspect.getsource(KeyGuard),
        *guide_source(),
        *(silent_source() if policy_source == BRIDGE / "policy.py" else []),
        source.replace(conversion, "return globals_, moves, ids, actions"),
        search_source.read_text(encoding="utf8"),
        (BRIDGE / "protect.py").read_text(encoding="utf8"),
        policy_source.read_text(encoding="utf8"),
    ]
    (out / "policy.py").write_text("\n".join(header), encoding="utf8")
    shutil.copyfile(LATE_VALUE, out / "late.npz")
    shutil.copyfile(SILENT_VALUE, out / "silent-value.npz")
    shutil.copyfile(ACT3_VALUE, out / "act3.npz")
    shutil.copyfile(WATCHER_RETRAINED, out / "watcher-double-168.npz")
    for hero, source in DOUBLE_VALUES.items():
        shutil.copyfile(source, out / f"{hero}-double.npz")
    models = MODELS if policy_source == BRIDGE / "policy.py" else V1_7_MODELS
    for hero, previous in ALTERNATE.items():
        shutil.copyfile(CITY_VALUES[hero], out / f"{hero}-city.npz")
        shutil.copyfile(models[hero], out / f"{hero}.npz")
        shutil.copyfile(previous, out / f"{hero}-previous.npz")


def bundle_encoder(root, out):
    bundle_students(out)
    bundle_comparisons(out)
    model = root / "models/pi3c10"
    cfg = json.loads((model / "agent.json").read_text(encoding="utf8"))
    # Only input features go through numpy. All the transformer layers run in ONNX.
    cfg["model"].update(layers=0, w_tower=0)
    with np.load(model / "agent.npz") as params:
        arrays = {k: params[k] for k in params if not k.startswith(("trunk.blocks.", "w_tower."))}
    np.savez(out / "encoder.npz", **arrays)
    g = demo.Runs(1, 1, [1])
    # Display metadata stays separate from the Ironclad-only consultation vocabulary.
    card_meta = g.env.static_tables()["card_meta"]
    run_cards = {
        name + "+" * up: {"type": int(card_meta[i, 0]), "cost": int(card_meta[i, 4 + up])}
        for i, name in enumerate(demo.V["card"])
        if i
        for up in (0, 1)
    }
    (out / "run-cards.json").write_text(json.dumps(run_cards), encoding="utf8")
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
    bundle_trace(out)


def bundle_comparisons(out):
    """Ship the recorded comparison pairs separately for on-demand playback."""
    info = check_versions()
    for hero, model in info["models"].items():
        for item in comparison_examples(info, hero):
            directory = Path("experiments") / ("browser-" + item.get("to", model["version"]))
            filename = f"match-{item['seed']}.json.gz"
            shutil.copyfile(
                directory / filename, out / f"match-{item.get('id', item['seed'])}.json.gz"
            )


def bundle_trace(out):
    source = "\n".join(
        inspect.getsource(fn)
        for fn in (
            demo.card,
            demo.move,
            demo.powers,
            demo.describe,
            demo.features,
            option,
            run_state,
        )
    )
    (out / "trace.py").write_text(
        source + "\n" + (BRIDGE / "trace.py").read_text(encoding="utf8"), encoding="utf8"
    )
