"""The trained agent's forward pass in numpy (the golden test's G3): the bridge runs the network on
the Mac without PyTorch (CLAUDE.md's one exception: inference only). numpy only; nothing here
imports torch, and the forward pass nothing of the trainer (`check_parity` reads the export's rule
for the kinds kept from the agent, ``sts_train.export_numpy.ruled_out_kinds``, which imports no torch).

    net = Net.load("runs/bridge/models/m3s1_act_1791175675")    # agent.npz + agent.json
    masked = net.logits(obs, mask)                             # [256] float32, -1e9 off the mask
    a = net.greedy(obs, mask)                                  # the greedy action (TIE's rule)
    masked, value = net.forward(obs, mask)                     # the routed value (two stacks: below)
    masked, v, w = net.forward_both(obs, mask)                 # both critics (W None under one stack)

The files come from ``sts_train.export_numpy`` (on a Linux box, from a ``ppo.py`` checkpoint):
``agent.npz`` holds the checkpoint's parameters and buffers under their state-dict names (float32;
the featurizer's static card table and action layout as int64) and the number encoder's knots
and its piecewise-linear codes of the integers (``encoder.tables.knots_<class>``,
``encoder.tables.ple_<class>``); ``agent.json`` the architecture and encoding switches, the
observation schema the checkpoint was trained on (column offsets and enums), every token type's
slots (`featurizer._Group`'s columns and ranges), the row space's layout (``tables``) and the
checkpoint's sha256 and run. `Net` assembles the embedding matrix the token bags index once, at
load (`model.Tables.weight`: a function of the parameters alone; `assemble_weight`).

**Input: one observation as ``sts_env.VecEnv(num_envs=1)`` yields it.** ``obs`` maps a table name
to its array, ``ring[name][slot]`` for an env of one slot: ``scalars`` ``[1, 80]``, ``cards``
``[1, R, 15]``, ``cards_b``, ``hand_dmg``, ``monsters``, ``powers``, ``potions``, ``relics``, ``orbs`` (schema 2.0),
``options``, ``map`` (the last two with draft 7's ``meta`` switch), ``paths``, ``bags`` (draft 11's),
each in the env's dtype; the leading env axis of length 1 may be dropped. ``mask`` is ``ring["mask"][slot]`` (``[1, 256]`` or
``[256]``, nonzero = legal); when omitted, ``obs["mask"]`` is used. Extra tables are ignored, and
a schema that appends columns (1.11 against a 1.10 checkpoint) reads as the checkpoint's: every
column is addressed by the checkpoint's offsets, as ``sts_train.eval.load_checkpoint`` does.

**What it computes** is `sts_train.encoding`'s ``TransformerAgent.forward`` for that one sample
in the padded layout (float32): the featurizer's token bags (`Featurizer.forward`: every slot is
``clamp(v, lo, hi)``, a row when above ``lo``), each token the sum of its rows plus, for the
player and the monsters, the HP fraction's piecewise-linear number, then the per-type mixer; the
pre-norm trunk with the relation biases (same creature, action and source, siblings); the policy
logit ``<W_pi A_q, R> / sqrt(d)`` of every legal action's token at its action index, and the value
head of the sample's decision kind. One sample has no padding, so the key padding bias is zero.
GELU's erf is Abramowitz-Stegun 7.1.26 (absolute error below 1.5e-7, float64), the only
approximation besides float32 rounding order. Every encoding switch of the export is ported, draft
10's ``final`` included (its burning elite: EMERALD read as ELITE plus a derived flag, on a
MAPNODE and in a MAP option's content; its other flags are direct slots).

**Draft 11** (``paths``, the map paths; `sts_train.encoding.featurizer`'s module docs "Draft 11"):
the observation's ``paths`` and ``bags`` tables (schema 1.19) are read like any other. No MAPNODE
token; one ROOM token wherever the ``map`` table has a node (every decision of an act or run
episode, combat included), whose slots read ``paths`` row 0 (the current node: its symbol in
``E_room`` with EMERALD as ELITE plus ``room.burning``, its row, P(r)'s block of path columns); a MAP
option's CHOOSE_OPTION adds P(r) of ``paths`` row 1 + its option row and keeps its option row as
source. The ROOM token's four bags are the one summand that is not a row (`model.TokenEncoder.
_vectors`): per bag ``M_bag (sum_i p_i T[ref_i])``, ``p`` = ``bags.p`` / 10000 cast to float32,
``T`` the embedding matrix (``qroll``'s ``E_room``, ``event``'s ``E_event``) or for the encounter
bags the encounter table ``[128, d]`` (each encounter's ``E_encounter`` row plus its expected
monsters' ``E_monster`` rows times count / 100, from the checkpoint's ``featurizer.enc_monster``/
``enc_count``; built once at load), ``M_bag`` the bias-free map ``encoder.room_bags.<bag>``; added
after the rows, before the type's mixer. The coding comes from ``agent.json``'s
``featurizer.paths`` (`sts_train.export_numpy.featurizer_spec`). **Wing Boots** (schema 1.20; the
export's ``encoding.wing``, which the trainer resolves from the checkpoint's schema): P(r) adds the
flights to the burning elite in ``E_flights`` (count + 1 up to ``flights_max``, else the last row; no
row unless the node exists and ``green_key`` is 1 or 2), a MAP option's CHOOSE_OPTION the flag
``action.needs_wing``; a schema-1.19 export (ts_map's) reads a 1.20 observation's ``paths`` at its
own 20 columns, as any appended columns, but 1.20 also changes ``green_key``'s values under Wing
Boots (a node is reachable when its flights fit the charges left), which such a network never saw
(the trainer's evaluations read the same values).

**Draft 12** (``draw``, the draw odds; schema 1.21; `sts_train.encoding.featurizer`'s module docs
"Draft 12"): the observation's ``cards_draw`` and ``next_hand`` tables, which the bridge's replica (the
Rust encoder) writes as the env does. CARD's last slots read ``cards_draw``'s three odds on the token's
row as the rounded percent (``(p + 50) // 100``, the trainer's `featurizer.draw_percent`), PLAYER's
last slots ``next_hand``'s nine numbers; both blocks are derived values of another table than the
token's own, their columns ``agent.json``'s ``featurizer.draw`` (`sts_train.export_numpy.
featurizer_spec`). `Net.draw_cases` names what an observation exercises (`check_parity`'s ``draw``).

**Draft 15** (``route``, the map's route columns and the root; schema 1.26; `sts_train.encoding.
featurizer`'s module docs "Draft 15"; ported 2026-11-16): P(r) gains the 26 route columns of ``paths``
(direct reads after every other slot of P(r), Wing Boots' flights included: ``featurizer.paths``'
``route_cols``), on the ROOM token and on a MAP option's CHOOSE_OPTION alike. And the root is read:
where ``paths`` row 0 holds the root (``exists`` 1 with ``row`` 0, before an act's first map click:
Neow's decisions, each act's first map screen; `Net._is_root`) the ROOM token reads the row as a
node's (its symbol 0 and row 0 add no row), except that P(root), every slot of it, is no summand of
the token's own: its rows (read by the root's own group of P(r)'s slots, ``featurizer.paths``'
``root_path``) are summed and put through the bias-free map ``encoder.room_root``, added after the
bags' maps and before the type's mixer (`model.TokenEncoder._vectors`); at a node P(r) is the token's
own and the root's bag is empty. An export without the switch reads P(r)'s draft-11 columns of the
wider table and takes the root as no node (`Net._node_row`, the guard), as it was trained to.
`Net.paths_cases` names a root's row ``room_root`` (``room_no_node`` without the switch) and the rows
whose route numbers are above 0 (``route_root``, ``route_node``, ``route_dest``).

**Draft 16** (the switch: schema 2.0, the other characters; `sts_train.encoding.featurizer`'s module docs "Draft
16"; docs/research/2026-11-22-multichar/switch section 2; ported 2026-11-23). No switch: every export reads it, and an
export of before (no ORB among ``featurizer.token_types``) is refused, naming the re-export of its migrated
checkpoint. One ORB token per ``orbs`` row whose ``orb_id`` is not 0 (an empty slot has Empty's id), after the POTION
tokens: its slots are the export's ORB group (the identity, the passive and evoke amounts, and the derived ``slot``,
the row + 1); its creature is the player, it has no source. PLAYER's derived ``orb_slots`` is the number of those
rows; GLOBAL's derived ``source_power`` is the select opener's id when its kind is POWER (a select a power's hook
opens, read in ``E_power``). Every other new summand (PLAYER's character and stance, GLOBAL's last card type and three
counters) is a direct column, and the wider typed-effect columns (``featurizer.effect_keys``, the buffers
``featurizer.eff_src``, ``eff_const``, ``eff_flag``) are read as before: nothing here names them.

**Per-group policy matrices** (``ppo.py --policy-heads kind3``; `sts_train.encoding.model`'s
``POLICY_GROUPS``; ported 2026-11-16): ``w_pi.weight`` is ``[3, d, d]``, one ``W_pi`` per group of
decisions, and the observation's group picks the matrix its logits read (`Net._policy_matrix`, the
trainer's ``TransformerAgent.groups``): group 0 in combat (``scalars.turn > 0``, whatever the kind),
else the decision kind's group in ``agent.json``'s ``model.policy_kind_group`` (the trainer's
``kind_group`` buffer: ``OUT_OF_COMBAT_GROUP`` by kind code, a code past the list clamped to its end).

**Two stacks** (``ppo.py --stacks shared``; `sts_train.encoding.model`'s module docs, "Stacks";
track E, 2026-10-09): the export's ``model.stacks`` is ``"shared"`` and ``agent.npz`` holds the macro
critic ``w.0``/``w.2`` beside ``v.0``/``v.2``, a second two-layer head over the same VALUE readout
(per decision kind under ``value_heads="kind"``, as ``v``). `forward`'s value is then the trainer's
**routed** value, ``agent(obs)``: V where ``scalars.turn > 0`` (the row is in combat; a combat
start's first decision included), W elsewhere; ``stack="macro"`` gives W at any row and
``stack="combat"`` V, as ``agent(obs, stack=...)`` (the search's macro lines price their leaves
with W: `sts_bridge.search`); `forward_both` returns the logits and both critics. A one-stack export
(``stacks`` absent or ``"one"``) has V alone and refuses a ``stack``, as the trainer's
``check_stack`` does; ``"two"`` (a second trunk and policy matrix) is never exported
(`sts_train.export_numpy.check_stacks`) and refused here.

**The W tower** (``ppo.py --w-tower N``; `sts_train.encoding.model`'s module docs "The W tower";
ported 2026-11-16): the export's ``model.w_tower`` is N and ``agent.npz`` holds N more blocks
``w_tower.blocks.<i>`` (the trunk's block, their own weights and relation betas, no final LayerNorm).
W then reads the tower's output at the VALUE token, the tower run over the trunk's (normalised)
outputs of every token under the same relations; the policy's logits and V read the trunk alone, so
a pass that asks for neither W nor the routed value out of combat never runs the tower (`Net.logits`,
`Net.greedy`). The tower's own inputs (``--w-boss``, ``--w-map``: ``w_tower.inputs.*``), the V tower
and the advantage head stay unported and refused.

**A W fit's export** (``sts_train.export_numpy --w-fit``; the win-probability display, `sts_bridge.wtrack`): a
network of the policy's architecture whose W is the logit of P(the run kills the Heart), valid at map selection screens
(`Net.map_screen`); ``agent.json``'s ``w_fit`` says so (`Net.w_fit`), and the bridge reads its W alone
(``forward(..., stack="macro")``), never its policy heads. **A win-probability V's export** (the same command on a
``vpfit`` checkpoint; 2026-11-17) is the same network read the same way, its output the logit of P(the run kills the
Heart) inside a fight, valid at a fight's turn starts (the first decision of each player turn): ``w_fit.rows`` is
``"turn_start"`` (`Net.fit_rows`; a W fit's ``"map_screen"``, the default of an export from before the key).

**Greedy** is not a plain argmax: identical actions (two Strikes in hand aimed at one monster, two
Defends at Armaments, Match and Keep's face-down cards) have logits equal up to float noise (below
3e-6 on the parity vectors), so a plain argmax picks among them by the noise of the machine and
the batch size (torch's own one-at-a-time and batched passes disagree on 8% of the parity
vectors), while distinct actions' logits differ by 1e-3 or more. `greedy_action` takes the lowest action
index among the legal actions within `TIE` (1e-4) of the largest logit: the same choice on any
machine. The bridge's simulated prediction of a seed must play this rule too
(``sts_train.export_numpy`` records its whole episodes with it).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Encoding draft 17's gate (`sts_train.encoding.spec_data.INTENT_GATE_OPEN_ABOVE`: this module imports nothing of the
# trainer): a network with a beta_intent above it reads the INTENT tokens, which this port does not build (`Net.__init__`).
INTENT_GATE_OPEN_ABOVE = -25.0

NEG = np.float32(-1e9)  # the trainer's logit off the mask (`sts_train.models.NEG`)
TIE = 1e-4  # `greedy_action`'s tie band (module docs; `sts_train.export_numpy.TIE`)
FORMAT = "sts-numpy-agent"
FORMAT_VERSION = 1

# The derived values this module computes, per token type: a group naming another one belongs to
# an encoding this port does not know (`Net.__init__` refuses it).
_DERIVED = {
    "GLOBAL": {"source_card", "source_relic", "source_potion", "chances", "source_power"},  # draft 16: source_power
    "VALUE": set(),
    "PLAYER": {"incoming", "incoming_net", "next_hand", "orb_slots"},  # draft 12: next_hand; draft 16: orb_slots
    "MONSTER": {"hp_block", "intent_total"},
    "CARD": {"pos", "price", "id_upgraded", "id_base", "ctype", "ctarget", "cost_kind", "effects", "effect_flags",
             "dmg_live", "blk_live", "draw_odds"},  # draft 12: draw_odds
    "POWER": {"side", "amount_neg", "amount2_neg"},
    "RELIC": set(),
    "POTION": set(),
    "ORB": {"slot"},  # draft 16
    "OPTION": {"o_kind"},  # + "o_<feature>" for every option feature (checked in __init__)
    "MAPNODE": {"x1", "y1", "edges", "dyn", "burning"},
    "ROOM": {"room_symbol", "burning", "path"},  # draft 11
    "ACTION": {"verb", "id_upgraded", "id_base", "ctype", "ctarget", "cost_kind", "effects", "effect_flags", "dmg_live",
               "blk_live", "potion_id", "potency", "targeted", "hover_dmg", "target_left", "lethal", "purpose",
               "sel_loc", "skip", "price", "o_kind", "path", "needs_wing"},
}


def assemble_weight(spec: dict, a: dict[str, np.ndarray], d: int) -> np.ndarray:
    """`model.Tables.weight`: ``[rows, d]``, row 0 zero, then each segment of the row space in
    order (``spec["segments"]``): a categorical table's rows; a number key's ``N_k(v)`` for every
    integer ``v`` of its range, ``ple_c @ U_k`` or for a shared class ``(ple_c @ Z_c) @ P_k^T``; a
    flag's row."""
    ple = {cls: np.asarray(a[f"encoder.tables.ple_{cls}"], dtype=np.float32) for cls in spec["ple"]}
    codes = {cls: ple[cls] @ np.asarray(a[p], dtype=np.float32) for cls, p in spec["code_param"].items()}
    parts = [np.zeros((1, d), dtype=np.float32)]
    for seg in spec["segments"]:
        kind, param = seg["kind"], np.asarray(a[seg["param"]], dtype=np.float32)
        if kind == "cat":
            parts.append(param)
        elif kind == "num":
            cls = seg["cls"]
            parts.append(codes[cls] @ param.T if cls in codes else ple[cls] @ param)
        elif kind == "flag":
            parts.append(param[None])
        else:
            raise ValueError(f"row space segment of kind {kind!r}")
    w = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
    if w.shape != (spec["rows"], d):
        raise ValueError(f"the assembled weight is {w.shape}, the row space {(spec['rows'], d)}")
    return w


def model_files(path: str | Path) -> tuple[Path, Path]:
    """The ``.json`` and ``.npz`` an export path names (`Net.load`): ``DIR/agent.{json,npz}`` for a
    directory, else the prefix's ``PREFIX.{json,npz}`` (a path ending in either suffix names the
    pair too)."""
    p = Path(path)
    if p.is_dir():
        base = str(p / "agent")
    elif p.suffix in (".npz", ".json"):
        base = str(p)[: -len(p.suffix)]
    else:
        base = str(p)
    return Path(base + ".json"), Path(base + ".npz")


def resolve_model(path: str | Path, cwd: str | Path | None = None) -> Path:
    """``path`` (``--model``) as an absolute path, a relative one taken from ``cwd`` (default the
    process's), checked to name an export (`model_files`: ``DIR/agent.{json,npz}`` or
    ``PREFIX.{json,npz}``). Raises FileNotFoundError saying what was looked for. The bridge's agent
    runs with the game's directory as its cwd, so a job must carry the absolute path."""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path(cwd if cwd is not None else Path.cwd()) / p
    p = Path(os.path.normpath(p))
    spec, npz = model_files(p)
    if not (spec.is_file() and npz.is_file()):
        raise FileNotFoundError(
            f"no network export at {p}: neither {p / 'agent.json'} and {p / 'agent.npz'} (an export directory, "
            f"sts_train.export_numpy's) nor {spec} and {npz} (a prefix) exist")
    return p


def export_character(model: str | Path) -> str:
    """The class an export plays (its ``agent.json``'s ``env_config.sts.character``; absent, or no ``env_config``: the
    Ironclad, every export from before the multi-character port). Raises OSError or ValueError on an unreadable
    ``agent.json``."""
    spec = json.loads(model_files(model)[0].read_text())
    return ((spec.get("env_config") or {}).get("sts") or {}).get("character", "ironclad")


def heart_run_refusal(model: str | Path) -> str | None:
    """Why the exported network at ``model`` cannot play a heart run (the final act on), or None
    when it can: it must have encoding draft 10 (``final=1``), which reads the burning elite's
    EMERALD node as an ELITE plus its flag and the keys; a lower draft would embed EMERALD in an
    ``E_room`` row it never trained (`sts_train.eval.check_final_act`'s rule)."""
    path = model_files(model)[0]
    try:
        spec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        return f"cannot read {path}: {e}"
    enc = spec.get("encoding") or {}
    if spec.get("model", {}).get("kind", "transformer") == "transformer" and not enc.get("final"):
        args = (spec.get("model") or {}).get("args") or {}
        return (f"{Path(model).name} has encoding {args.get('enc') or 'the baseline'!r} without draft 10 (final=1): a heart run "
                "shows the final act's burning elite, keys and facing, which it cannot read. Pass --act3-only for today's "
                "act3-only run, or export a draft-10 checkpoint (a heart-run training's, or this run's grown with "
                "`sts_train.export_numpy --grow-final`: notes/operations.md \"The golden test\")")
    return None


def greedy_action(masked_logits: np.ndarray, tie: float = TIE) -> int:
    """The greedy action of masked logits ``[256]``: the lowest action index whose logit is within
    ``tie`` of the largest (module docs)."""
    ml = np.asarray(masked_logits)
    return int(np.flatnonzero(ml >= ml.max() - tie)[0])


def erf(x: np.ndarray) -> np.ndarray:
    """erf, elementwise (Abramowitz and Stegun 7.1.26 in float64; absolute error < 1.5e-7)."""
    z = np.abs(x.astype(np.float64))
    t = 1.0 / (1.0 + 0.3275911 * z)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return np.sign(x) * (1.0 - poly * np.exp(-z * z))


def gelu(x: np.ndarray) -> np.ndarray:
    """``nn.GELU()`` (the exact form): ``x * (1 + erf(x / sqrt 2)) / 2``, float32 out."""
    return (0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))).astype(np.float32)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    """``nn.LayerNorm`` over the last axis (biased variance), float32."""
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdims=True)
    return (xc / np.sqrt(var + np.float32(eps)) * w + b).astype(np.float32)


@dataclass
class Linear:
    """``y = x W^T + b`` with ``W^T`` kept contiguous (``b`` None: no bias)."""

    wt: np.ndarray
    b: np.ndarray | None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = x @ self.wt
        return y if self.b is None else y + self.b


@dataclass
class Tokens:
    """One observation's tokens in sequence order (the featurizer's output, for debugging):
    per token its type name, row indices into `Net.weight` (0 = none), creature and
    source ids (spec §2.5) and action index (-1 for a state token); draft 11's bags (``mix``:
    token type -> ``(ref [m, R], p [m, R] float64, bag [m, R])`` of its m tokens, `Net._bags`; under
    draft 15 a fourth entry, ``root [m, P]``: the row indices of P(root) at a ROOM token whose
    ``paths`` row 0 is the root, 0 at a node, which `Net._embed` sums through ``encoder.room_root``)."""

    types: list[str]
    idx: list[np.ndarray]
    creature: np.ndarray
    src: np.ndarray
    action: np.ndarray
    mix: dict | None = None


@dataclass
class _Group:
    """`featurizer._Group` as exported: the direct columns, then the derived values by name."""

    cols: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    off: np.ndarray
    derived: list[tuple[str, int]]
    type_row: int


class Net:
    """The exported agent (module docs). Build it with `Net.load`."""

    def __init__(self, cfg: dict, arrays: dict[str, np.ndarray]):
        if cfg.get("format") != FORMAT or cfg.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"not a {FORMAT} v{FORMAT_VERSION} export: {cfg.get('format')!r} v{cfg.get('format_version')!r}")
        self.cfg = cfg
        m, enc, f = cfg["model"], cfg["encoding"], cfg["featurizer"]
        # Draft 16 (module docs): an export of before the switch (encoder draft 15) has no ORB token type and reads another
        # observation; it is re-exported from its migrated checkpoint, never read here. (Every export records its token
        # types; an agent.json without them is refused below by what it lacks.)
        if "token_types" in f and "ORB" not in f["token_types"]:
            version = ".".join(map(str, (cfg.get("schema") or {}).get("version") or [])) or "1.x"
            raise ValueError(f"an export of before the switch (schema {version}, token types without ORB: encoder draft 15): the "
                             "numpy network reads encoder draft 16 (schema 2.0). Re-export it: migrate its checkpoint (python -m "
                             "sts_train.migrate_switch), then export the migrated checkpoint (python -m sts_train.export_numpy) "
                             "and check it (python -m sts_bridge.net DIR)")
        if m["kind"] != "transformer":
            raise ValueError(f"only the transformer is exported, not {m['kind']!r}")
        self.enc = enc
        # Draft 11 (module docs): the ROOM token, the MAP actions' destinations, the bags' coding.
        self.paths = bool(enc.get("paths", False))
        self.wing = False  # draft 11's Wing Boots columns (schema 1.20), set below
        if self.paths and not f.get("paths"):
            raise ValueError("an export with encoding draft 11 (paths=1) whose agent.json lacks featurizer.paths (the bags' "
                             "coding): exported before the bridge ported the draft; export the checkpoint again")
        # Draft 15 (module docs): P(r)'s 26 route columns, the root read on the ROOM token through the map
        # encoder.room_root. Without the switch this network reads draft 11's P(r) and takes the root as no node (`_node_row`).
        self.route = bool(enc.get("route", False))
        has_root_map = any(str(k).startswith("encoder.room_root.") for k in arrays)
        if self.route != has_root_map:
            raise ValueError(f"encoding.route {self.route} with{'' if has_root_map else 'out'} the root's map "
                             "(encoder.room_root.weight): the export's encoding and arrays disagree about draft 15 (route=1)")
        if self.route and not (self.paths and "route_cols" in f["paths"] and "root_path" in f["paths"]):
            raise ValueError("an export with encoding draft 15 (route=1) whose agent.json lacks featurizer.paths.route_cols or "
                             "root_path (the route columns, the root's group of slots): export the checkpoint again")
        # Draft 12 (module docs): the columns CARD's and PLAYER's draw slots read, and the odds' unit per percent.
        self.draw = bool(enc.get("draw", False))
        if self.draw:
            fd = f.get("draw")
            if not fd:
                raise ValueError("an export with encoding draft 12 (draw=1) whose agent.json lacks featurizer.draw: export the "
                                 "checkpoint again")
            self.draw_card_cols = np.asarray(fd["card_cols"], dtype=np.int64)
            self.draw_player_cols = np.asarray(fd["player_cols"], dtype=np.int64)
            self.draw_unit = int(fd["unit_per_percent"])
        self.d, self.heads, self.eps = int(m["d_model"]), int(m["heads"]), float(m["ln_eps"])
        self.actions, self.value_heads, self.n_heads = int(m["actions"]), m["value_heads"], int(m["value_head_count"])
        self.tables = list(m["tables"])
        self.shapes = {t: tuple(cfg["schema"]["tables"][t]["shape"]) for t in self.tables + ["mask"]}
        self.col = f["col"]
        self.card_col = f["card_col"]
        self.enum = f["enum"]
        self.verb = f["verb"]
        self.k = f["constants"]
        self.token_types = list(f["token_types"])
        self.option_features = list(f["option_features"])
        self.option_reads = [tuple(r) for r in f["option_reads"]]
        self.entity_kind = int(f["entity_kind"])
        self.entity_cols = list(f["entity_cols"])
        self.entity_reads = [tuple(r) for r in f["entity_reads"]]
        self.option_shift = dict(f["option_shift"])
        self.effect_keys = list(f["effect_keys"])
        self.history_columns = list(f.get("history_columns") or [])
        # Draft 10 (`final`): the burning elite's symbol and the one it reads as.
        self.final = bool(enc.get("final", False))
        if self.final:
            self.emerald, self.emerald_as = (int(self.enum["room_symbol"][v]) for v in ("EMERALD", "ELITE"))
        self.groups: dict[str, _Group] = {}
        for name, g in f["groups"].items():
            known = _DERIVED[name] | ({"o_" + n for n in self.option_features} if name in ("OPTION", "ACTION") else set())
            unknown = [n for n, _ in g["derived"] if n not in known]
            if unknown:
                raise ValueError(f"token type {name}: derived values {unknown} are not implemented here")
            self.groups[name] = _Group(
                np.asarray(g["cols"], dtype=np.int64), np.asarray(g["lo"], dtype=np.int64),
                np.asarray(g["hi"], dtype=np.int64), np.asarray(g["off"], dtype=np.int64),
                [(n, int(k)) for n, k in g["derived"]], int(f["type_row"][name]),
            )
        a = {k: np.asarray(v) for k, v in arrays.items()}
        i64 = lambda name: a[name].astype(np.int64)  # noqa: E731
        self.lay_verb, self.lay_src, self.lay_tgt = (i64("featurizer." + n) for n in ("lay_verb", "lay_src", "lay_tgt"))
        self.ctype, self.ctarget = i64("featurizer.ctype"), i64("featurizer.ctarget")
        self.eff_src, self.eff_const, self.eff_flag = (i64("featurizer." + n) for n in ("eff_src", "eff_const", "eff_flag"))
        f32 = lambda name: np.ascontiguousarray(a[name], dtype=np.float32)  # noqa: E731
        lin = lambda p, bias=True: Linear(np.ascontiguousarray(f32(p + ".weight").T), f32(p + ".bias") if bias else None)  # noqa: E731
        self.weight = assemble_weight(cfg["tables"], a, self.d)
        # The HP fractions' numbers (`Tables.number`): phi(v) against the class's knots, times the
        # key's table U_k [T, d], or for a shared class (Z_c P_k^T).
        self.knots, self.frac = {}, {}
        for t, fr in cfg["tables"]["fraction"].items():
            cls, p = fr["cls"], f32(fr["param"])
            self.knots[t] = f32(f"encoder.tables.knots_{cls}")
            code = cfg["tables"]["code_param"].get(cls)
            self.frac[t] = np.ascontiguousarray(f32(code) @ p.T) if code else p
        self.mixer = None
        if enc["mixer"]:
            self.mixer = {
                t: (f32(f"encoder.mixer.{t}.0.weight"), f32(f"encoder.mixer.{t}.0.bias"), lin(f"encoder.mixer.{t}.1"), lin(f"encoder.mixer.{t}.3"))
                for t in self.token_types
            }
        def block(p: str) -> dict:  # one pre-norm block's weights (`_block`): the trunk's, the W tower's
            return {
                "ln1": (f32(p + ".ln1.weight"), f32(p + ".ln1.bias")), "ln2": (f32(p + ".ln2.weight"), f32(p + ".ln2.bias")),
                "qkv": lin(p + ".qkv"), "proj": lin(p + ".proj"), "fc1": lin(p + ".mlp.0"), "fc2": lin(p + ".mlp.2"),
                "same": f32(p + ".beta_same"), "src": f32(p + ".beta_src"),
                "sib": f32(p + ".beta_sib") if enc["siblings"] else None,
            }

        self.blocks = [block(f"trunk.blocks.{i}") for i in range(int(m["layers"]))]
        self.ln = (f32("trunk.ln.weight"), f32("trunk.ln.bias"))
        # The policy matrix: the one shared W_pi, or (kind3, module docs) one per group of decisions.
        self.policy_heads = str(m.get("policy_heads") or "shared")
        w_pi = f32("w_pi.weight")
        if self.policy_heads == "shared":
            if w_pi.ndim != 2:
                raise ValueError(f"model.policy_heads 'shared' with w_pi.weight of shape {w_pi.shape}: one matrix expected "
                                 "(a --policy-heads kind3 export names its groups)")
            self.w_pi = [Linear(np.ascontiguousarray(w_pi.T), None)]
            self.kind_group = None
        elif self.policy_heads == "kind3":
            groups, by_kind = m.get("policy_groups"), m.get("policy_kind_group")
            if w_pi.ndim != 3 or not groups or not by_kind or w_pi.shape[0] != len(groups):
                raise ValueError(f"model.policy_heads 'kind3' with w_pi.weight of shape {w_pi.shape}, policy_groups {groups!r} and "
                                 f"policy_kind_group {by_kind!r}: one matrix per group and each decision kind's group expected")
            self.w_pi = [Linear(np.ascontiguousarray(w.T), None) for w in w_pi]
            self.kind_group = np.asarray(by_kind, dtype=np.int64)
            if self.kind_group.min() < 0 or self.kind_group.max() >= len(self.w_pi):
                raise ValueError(f"model.policy_kind_group {by_kind!r} names a group outside the {len(self.w_pi)} matrices")
        else:
            raise ValueError(f"model.policy_heads {self.policy_heads!r}: the numpy network knows shared and kind3")
        if self.paths:
            fp = f["paths"]
            self.path_cols = np.asarray(fp["path_cols"], dtype=np.int64)
            self.room_bags = list(fp["room_bags"])
            self.bag_tables = list(fp["bag_tables"])
            self.bag_meta = [tuple(int(v) for v in m) for m in fp["bag_meta"]]
            self.bag_unit = float(fp["bag_unit"])
            # Wing Boots' columns (schema 1.20; a 1.19 export has none): P(r)'s flights, a MAP action's needs_wing.
            self.wing = bool(enc.get("wing") or False)
            if self.wing:
                self.flights_max = int(fp["flights_max"])
                self.green_key_meant = [int(v) for v in fp["green_key_meant"]]
            self.room_maps = {b: lin(f"encoder.room_bags.{b}", bias=False) for b in self.room_bags}
            self.enc_table = self._encounter_table(a, fp)
            if self.route:  # draft 15: the route columns, the root's own group of P(r)'s slots, the root's map
                self.route_cols = np.asarray(fp["route_cols"], dtype=np.int64)
                self.root_lo, self.root_hi, self.root_off = (np.asarray(fp["root_path"][n], dtype=np.int64) for n in ("lo", "hi", "off"))
                self.room_root = lin("encoder.room_root", bias=False)
        self.v1, self.v2 = lin("v.0"), lin("v.2")
        # Two stacks (module docs): ``shared``'s macro critic W over the same VALUE readout, routed by
        # ``scalars.turn``; ``two`` (a second trunk and policy matrix) is not exported.
        self.stacks = str(m.get("stacks") or "one")
        has_w = "w.0.weight" in a
        # The W tower (module docs): N blocks of its own over the trunk's outputs, W reading their VALUE output. Its own
        # inputs (--w-boss, --w-map: w_tower.inputs.*) are unported.
        n_tower = int(m.get("w_tower") or 0)
        if any(k.startswith("w_tower.inputs.") for k in a) or int(m.get("w_boss") or 0) or int(m.get("w_map") or 0):
            raise ValueError("an export with the W tower's own inputs (--w-boss / --w-map: w_tower.inputs.*): the numpy network "
                             "has no port of them (sts_train.export_numpy refuses such checkpoints)")
        tower_blocks = sorted({int(k.split(".")[2]) for k in a if k.startswith("w_tower.blocks.")})
        if tower_blocks != list(range(n_tower)) or any(k.startswith("w_tower.") and not k.startswith("w_tower.blocks.") for k in a):
            raise ValueError(f"model.w_tower {n_tower} with the W tower's arrays {sorted(k for k in a if k.startswith('w_tower.'))[:4]}"
                             f"... (blocks {tower_blocks}): the export's model block and arrays disagree about the --w-tower layers")
        if n_tower and str(m.get("stacks") or "one") != "shared":
            raise ValueError(f"model.w_tower {n_tower} under stacks {m.get('stacks')!r}: the W tower reads W over the shared trunk")
        self.w_tower = [block(f"w_tower.blocks.{i}") for i in range(n_tower)]
        if any(k.startswith("v_tower.") for k in a) or int(m.get("v_tower") or 0):
            raise ValueError("a --v-tower export (V read through layers of its own over the trunk's outputs): the numpy network "
                             "reads V from the trunk (sts_train.export_numpy refuses such checkpoints)")
        if any(k.startswith("a_head.") for k in a) or int(m.get("a_head") or 0):
            raise ValueError("a --a-head export (the advantage head A(y, a) over the action tokens): the numpy network has no "
                             "such head (sts_train.export_numpy refuses such checkpoints)")
        if any(k.startswith("wi.") for k in a) or int(m.get("wi") or 0):
            raise ValueError("a --wi 1 export (the WhatIf tokens in the W tower's input: wi.*): the numpy network has no such "
                             "tokens (sts_train.export_numpy refuses such checkpoints)")
        if self.stacks == "two":
            raise ValueError("a --stacks two export (a second trunk and policy matrix for the decisions out of combat): the "
                             "numpy network has one trunk (sts_train.export_numpy refuses such checkpoints)")
        # Encoding draft 17 (the INTENT tokens): this port builds no INTENT token and reads none of PLAYER's four incoming
        # numbers, which is exactly a network whose gate is closed (every attention head's beta_intent at or below -25:
        # `sts_train.encoding.spec_data.INTENT_GATE_OPEN_ABOVE`; such a network builds none either). An open one is refused.
        gates = [k for k in a if k.endswith(".beta_intent")]
        if any(float(np.max(a[k])) > INTENT_GATE_OPEN_ABOVE for k in gates):
            raise ValueError("an export whose INTENT gate is open (encoding draft 17: a beta_intent above "
                             f"{INTENT_GATE_OPEN_ABOVE:g}; the network reads the INTENT tokens of the intents table): the numpy "
                             "network builds no such token (sts_train.export_numpy refuses such checkpoints)")
        if self.stacks not in ("one", "shared") or has_w != (self.stacks == "shared"):
            raise ValueError(f"model.stacks {self.stacks!r} with{'' if has_w else 'out'} the macro critic's weights (w.*)")
        self.w1 = self.w2 = None
        self.col_turn = None
        if self.stacks == "shared":
            self.w1, self.w2 = lin("w.0"), lin("w.2")
            self.col_turn = int(self.col["scalars"]["turn"])

    def _encounter_table(self, a: dict[str, np.ndarray], fp: dict) -> np.ndarray:
        """Draft 11's encounter table ``[E, d]`` float32 (`Featurizer._encounters` and the encoder's
        ``embedding_bag`` over it): row ``e`` is encounter id ``e``'s ``E_encounter`` row (weight 1)
        plus its `encounter_meta` monsters' ``E_monster`` rows times their expected count (count /
        ``count_unit``), from the checkpoint's buffers; row 0 (no encounter) zero."""
        mon_id, count = (np.asarray(a[n]).astype(np.int64) for n in fp["encounter_buffers"])
        ids = np.arange(mon_id.shape[0], dtype=np.int64)
        lo, hi, off = self.bag_meta[self.bag_tables.index("E_encounter")]
        c = np.clip(ids, lo, hi)
        own = np.where(c > lo, c + off, 0)
        lo, hi, off = (int(v) for v in fp["monster_meta"])
        mid = np.clip(mon_id, lo, hi)
        mon = mid > lo
        rows = np.concatenate([own[:, None], np.where(mon, mid + off, 0)], 1)
        w = np.concatenate([(own > 0).astype(np.float64)[:, None],
                            np.where(mon, count.astype(np.float64) / float(fp["count_unit"]), 0.0)], 1).astype(np.float32)
        return np.ascontiguousarray((w[:, :, None] * self.weight[rows]).sum(1, dtype=np.float32))

    @property
    def has_w(self) -> bool:
        """Whether the export has the macro critic W (``--stacks shared``; module docs)."""
        return self.w1 is not None

    # ---- loading -----------------------------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path) -> "Net":
        """From a directory holding ``agent.npz`` and ``agent.json``, or a prefix ``DIR/NAME``
        (``NAME.npz`` and ``NAME.json``; a path ending in either suffix names the pair too):
        `model_files`. A relative path is the caller's cwd's (the bridge's agent runs in the game's
        directory: `sts_bridge.launch` hands it an absolute path, `resolve_model`)."""
        spec, npz = model_files(path)
        cfg = json.loads(spec.read_text())
        with np.load(npz) as z:
            arrays = {k: z[k] for k in z.files}
        return cls(cfg, arrays)

    # ---- the input ---------------------------------------------------------------------------
    def _table(self, obs: dict, name: str) -> np.ndarray:
        """One table of one observation as int64, without the env axis (module docs)."""
        if name not in obs:
            raise KeyError(f"the observation lacks table {name!r}")
        x = np.asarray(obs[name])
        want = self.shapes[name]
        if x.ndim == len(want) + 1 and x.shape[0] == 1:
            x = x[0]
        if x.ndim != len(want):
            raise ValueError(f"table {name!r}: shape {x.shape}, expected {want} (one observation, optionally [1, ...])")
        if x.shape[-1] < want[-1] or (name == "cards" and x.shape[-1] != want[-1]):
            # A schema may append columns; `cards` may not grow, as `cards_b` is read after it.
            raise ValueError(f"table {name!r}: {x.shape[-1]} columns, the checkpoint's schema has {want[-1]}")
        return x.astype(np.int64)

    # ---- the featurizer (`sts_train.encoding.featurizer`, one sample) --------------------------
    def _bag(self, name: str, x: np.ndarray | None, derived: dict[str, np.ndarray], m: int) -> np.ndarray:
        """``[m, slots + 1]`` row indices of ``m`` tokens of type ``name`` (`_Group.forward`)."""
        g = self.groups[name]
        parts = [x[:, g.cols]] if g.cols.size else []
        for dname, n in g.derived:
            v = np.asarray(derived[dname], dtype=np.int64)
            v = v[:, None] if v.ndim == 1 else v
            if v.shape != (m, n):
                raise ValueError(f"{name}: derived {dname!r} has shape {v.shape}, its slots ({m}, {n})")
            parts.append(v)
        if not parts:
            return np.full((m, 1), g.type_row, dtype=np.int64)
        c = np.clip(np.concatenate(parts, 1), g.lo, g.hi)
        rows = np.where(c > g.lo, c + g.off, 0)
        return np.concatenate([rows, np.full((m, 1), g.type_row, dtype=np.int64)], 1)

    def _content(self, x: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """C(r) of card rows ``x`` (`card_col` columns), and each card's hits (`_content`)."""
        c, loc, k, MISSING = self.card_col, self.enum["loc"], self.k, self.k["MISSING"]
        cid = np.clip(x[:, c["card_id"]], 0, self.ctype.shape[0] - 1)
        upgraded = x[:, c["upgrades"]] > 0
        cost = x[:, c["cost"]]
        d = {
            "id_upgraded": np.where(upgraded, cid, MISSING),
            "ctype": self.ctype[cid],
            "ctarget": self.ctarget[cid, upgraded.astype(np.int64)],
            "cost_kind": (cost == -1).astype(np.int64) + 2 * (cost == -2).astype(np.int64),
            "id_base": np.where(upgraded, MISSING, cid),
        }
        src = self.eff_src[cid]
        const = self.eff_const[cid]
        const = np.where(upgraded[:, None], const[:, :, 1], const[:, :, 0])
        col = lambda name: x[:, c[name]][:, None]  # noqa: E731
        value = np.where(src == k["SRC_D"], col("base_damage"),
                         np.where(src == k["SRC_B"], col("base_block"), np.where(src == k["SRC_M"], col("magic"), const)))
        present = src != k["SRC_NONE"]
        d["effects"] = np.where(present, value, MISSING)
        d["effect_flags"] = self.eff_flag[cid]
        live = (x[:, c["loc"]] == loc["HAND"]) | (x[:, c["loc"]] == loc["LIMBO"])
        k_dmg, k_blk, k_hits = (self.effect_keys.index(n) for n in ("dmg", "block", "hits"))
        d["dmg_live"] = np.where(live & present[:, k_dmg], x[:, c["damage"]], MISSING)
        d["blk_live"] = np.where(live & present[:, k_blk], x[:, c["block"]], MISSING)
        return d, np.where(present[:, k_hits], value[:, k_hits], 1)

    def _option_content(self, o: np.ndarray, present: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """O(r) of option rows ``o`` (`_option_content`); ``present`` masks non-options."""
        oc, MISSING = self.col["options"], self.k["MISSING"]
        kind = o[:, oc["kind"]]
        if present is None:
            present = np.ones(kind.shape, dtype=bool)
        d = {"o_kind": np.where(present, kind, MISSING)}
        for name in self.option_features:
            d["o_" + name] = np.full(kind.shape, MISSING, dtype=np.int64)
        for code, col, feature in self.option_reads:
            v = o[:, oc[col]] + self.option_shift.get(feature, 0)
            d["o_" + feature] = np.where(present & (kind == code), v, d["o_" + feature])
        sel, eid = (o[:, oc[c]] for c in self.entity_cols)
        named = present & (kind == self.entity_kind)
        for code, feature in self.entity_reads:
            d["o_" + feature] = np.where(named & (sel == code), eid, d["o_" + feature])
        if self.final:  # draft 10: a MAP option to the burning elite reads ELITE, plus its flag
            to_map = present & (kind == self.enum["option_kind"]["MAP"])
            burning = to_map & (o[:, oc["p2"]] == self.emerald)
            d["o_map_symbol"] = np.where(burning, self.emerald_as, d["o_map_symbol"])
            d["o_burning"] = np.where(to_map, burning.astype(np.int64), MISSING)
        return d

    def _action(self, t: dict[str, np.ndarray], a: np.ndarray):
        """Bags, creature and source ids of the legal actions ``a`` (`Featurizer._action`)."""
        sc, cc, mc, pc = self.col["scalars"], self.card_col, self.col["monsters"], self.col["potions"]
        loc, V, k, MISSING = self.enum["loc"], self.verb, self.k, self.k["MISSING"]
        scal, mon = t["scalars"], t["monsters"]
        verb, srow, tgt = self.lay_verb[a], self.lay_src[a], self.lay_tgt[a]
        play, select = verb == V["PLAY"], verb == V["SELECT_CARD"]
        is_card = play | select
        is_pot = (verb == V["USE_POTION"]) | (verb == V["DISCARD_POTION"])
        targeted = tgt >= 0
        row = np.maximum(srow, 0)
        cr = np.minimum(row, t["cards"].shape[0] - 1)
        x = np.concatenate([t["cards"][cr], t["cards_b"][cr]], 1)
        d, hits = self._content(x)
        gate = lambda cond, v: np.where(cond if v.ndim == 1 else cond[:, None], v, MISSING)  # noqa: E731
        d = {name: gate(is_card, v) for name, v in d.items()}
        sel_loc = x[:, cc["loc"]]
        price = x[:, cc["price"]]
        x = gate(is_card, x)
        pot = t["potions"][np.minimum(row, t["potions"].shape[0] - 1)]
        tc = np.maximum(tgt, 0)
        hover = t["hand_dmg"][np.minimum(row, t["hand_dmg"].shape[0] - 1), tc]
        aimed = play & targeted
        d.update(
            verb=verb,
            potion_id=gate(is_pot, pot[:, pc["potion_id"]]),
            potency=gate(is_pot, pot[:, pc["potency"]]),
            targeted=targeted.astype(np.int64),
            hover_dmg=gate(aimed, hover),
            purpose=gate(select | (verb == V["CONFIRM"]), np.full(a.shape, scal[sc["select_purpose"]])),
            sel_loc=gate(select, sel_loc),
            skip=gate(verb == V["SKIP"], np.full(a.shape, scal[sc["skip_meaning"]])),
        )
        if self.enc["hints"]:
            target = mon[tc]
            left = np.maximum(target[:, mc["hp"]] + target[:, mc["block"]] - hits * np.maximum(hover, 0), 0)
            d.update(target_left=gate(aimed, left), lethal=(aimed & (left == 0)).astype(np.int64))
        creature = np.where(targeted, tgt + k["MONSTER_CREATURE_BASE"], 0)
        src = np.where(is_card, srow + k["CARD_SRC_BASE"], np.where(is_pot, srow + k["POTION_SRC_BASE"], 0))
        if self.enc["meta"]:
            oc, okind = self.col["options"], self.enum["option_kind"]
            choose = verb == V["CHOOSE_OPTION"]
            orow = t["options"][np.minimum(row, t["options"].shape[0] - 1)]
            d.update(self._option_content(orow, choose))
            d["price"] = gate(select & (sel_loc == loc["OFFER_SHOP"]), price)
            src = np.where(choose, srow + k["OPTION_SRC_BASE"], src)
            reward = choose & (orow[:, oc["kind"]] == okind["REWARD"])
            creature = np.where(reward, srow + k["ITEM_CREATURE_BASE"], creature)
            to_map = choose & (orow[:, oc["kind"]] == okind["MAP"])
            if self.enc["map_src"] == "node" and not self.paths:  # a MAP option's source: its node's MAPNODE token
                src = np.where(to_map, orow[:, oc["ref_row"]] + k["MAP_SRC_BASE"], src)
            if self.paths:  # draft 11: a MAP option's destination, `paths` row 1 + its option row
                n = t["paths"].shape[0]
                dest = t["paths"][np.clip(srow + 1, 0, n - 1)]
                on = to_map & (srow + 1 < n)
                d["path"] = np.where(on[:, None], self._path(dest), MISSING)
                if self.wing:  # Wing Boots: the move spends a charge
                    d["needs_wing"] = np.where(on, dest[:, self.col["paths"]["needs_wing"]], MISSING)
        return self._bag("ACTION", x, d, a.shape[0]), creature, src

    def _node_row(self, x: np.ndarray) -> np.ndarray:
        """``paths`` row-0 rows ``x [m, columns]`` as the current node's (`Featurizer._node_row`): a row whose ``row``
        is 0 reads as a zero row. Schema 1.26 writes the root there before the act's first map click (``exists`` 1 with
        ``row`` 0: Neow's decisions, each act's first map screen), where the schemas before wrote zeros; a network
        without encoder draft 15 reads no node there, as it was trained to (with it the root is read: `encode`)."""
        return x * (x[:, self.col["paths"]["row"]] != 0)[:, None]

    def _is_root(self, x: np.ndarray) -> np.ndarray:
        """Which ``paths`` row-0 rows ``x [m, columns]`` hold the root (`Featurizer.is_root`; schema 1.26): ``exists``
        with ``row`` 0, the virtual node below the act's first row, written before the act's first map click (a node's
        ``row`` is 1-16; a zero row is neither)."""
        pc = self.col["paths"]
        return (x[:, pc["exists"]] != 0) & (x[:, pc["row"]] == 0)

    def _path(self, x: np.ndarray) -> np.ndarray:
        """Draft 11's P(r) block of ``paths`` rows ``x [m, columns]`` (`Featurizer._path`): the path
        columns; with Wing Boots' columns (``wing``) then the flights to the burning elite as
        ``E_flights`` reads them (0 to ``flights_max`` the count + 1, more or 255 the last row, 0 no
        row where it carries no meaning: no node, ``green_key`` neither reachable nor unreachable);
        with draft 15 (``route``) then the 26 route columns, direct reads (a 0 adds no row)."""
        out = x[:, self.path_cols]
        if self.wing:
            pc = self.col["paths"]
            f, key = x[:, pc["flights_to_burning"]], x[:, pc["green_key"]]
            meant = (x[:, pc["exists"]] != 0) & np.isin(key, self.green_key_meant)
            flights = np.where(meant, np.where(f <= self.flights_max, f + 1, self.flights_max + 2), 0)
            out = np.concatenate([out, flights[:, None]], 1)
        if self.route:
            out = np.concatenate([out, x[:, self.route_cols]], 1)
        return out

    def _bags(self, bg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draft 11's bags of one ``bags`` table ``[R, 3]`` (`Featurizer._bags`): per entry its
        reference (a row of the embedding matrix, or for an encounter bag its row of the encounter
        table; 0 none), its probability (``p`` / 10000, float64; 0 on an unused row) and its bag (an
        index of ``room_bags``; -1 unused)."""
        bc = self.col["bags"]
        kind, ident = bg[:, bc["bag"]], bg[:, bc["id"]]
        ref, bag = np.zeros_like(ident), np.full_like(ident, -1)
        for j, (lo, hi, off) in enumerate(self.bag_meta):
            c = np.clip(ident, lo, hi)
            on = (kind == j + 1) & (c > lo)
            ref = np.where(on, c + (0 if self.bag_tables[j] == "E_encounter" else off), ref)
            bag = np.where(on, j, bag)
        return ref, np.where(bag >= 0, bg[:, bc["p"]].astype(np.float64) / self.bag_unit, 0.0), bag

    def encode(self, obs: dict, mask: np.ndarray | None = None) -> tuple[Tokens, dict[str, np.ndarray]]:
        """The observation's tokens (`Tokens`) and each HP fraction (``"PLAYER"``, ``"MONSTER"``:
        float64 per token of that type), as `Featurizer.forward` makes them for one sample."""
        t = {name: self._table(obs, name) for name in self.tables}
        mk = np.asarray(obs["mask"] if mask is None else mask)
        mk = mk[0] if mk.ndim == 2 and mk.shape[0] == 1 else mk
        if mk.shape != (self.actions,):
            raise ValueError(f"mask: shape {mk.shape}, expected ({self.actions},)")
        sc, mc, cc, pw, rc, po = (self.col[n] for n in ("scalars", "monsters", "cards", "powers", "relics", "potions"))
        k, MISSING, enum = self.k, self.k["MISSING"], self.enum
        scal, mon = t["scalars"], t["monsters"]
        types: list[str] = []
        idx: list[np.ndarray] = []
        creature: list[np.ndarray] = []
        src: list[np.ndarray] = []
        action: list[np.ndarray] = []
        frac: dict[str, np.ndarray] = {}

        def add(name, bags, cr=None, sr=None, act=None):
            m = bags.shape[0]
            types.extend([name] * m)
            idx.extend(bags)
            z = np.zeros(m, dtype=np.int64)
            creature.append(z if cr is None else np.broadcast_to(cr, (m,)).astype(np.int64))
            src.append(z if sr is None else np.asarray(sr, dtype=np.int64))
            action.append(z - 1 if act is None else np.asarray(act, dtype=np.int64))

        def fraction(hp, max_hp):
            return np.where(max_hp > 0, hp.astype(np.float64) / np.maximum(max_hp, 1).astype(np.float64), 0.0)

        # GLOBAL, VALUE, PLAYER: one token each.
        kind = enum["select_source_kind"]
        sk, sid = scal[sc["select_source_kind"]], scal[sc["select_source_id"]]
        gd = {
            "source_card": np.array([sid if sk == kind["CARD"] else MISSING]),
            "source_relic": np.array([sid if sk == kind["RELIC"] else MISSING]),
            "source_potion": np.array([sid if sk == kind["POTION"] else MISSING]),
            "source_power": np.array([sid if sk == kind["POWER"] else MISSING]),  # draft 16: a select a power's hook opens
        }
        if self.enc["history"]:  # draft 8: per mille -> percent
            gd["chances"] = (scal[[sc[c] for c in self.history_columns[:3]]] // 10)[None]
        add("GLOBAL", self._bag("GLOBAL", scal[None], gd, 1))
        if self.enc["value_token"]:
            add("VALUE", self._bag("VALUE", None, {}, 1))
        d = {}
        if self.enc["hints"]:
            incoming = (mon[:, mc["intent_dmg"]] * mon[:, mc["intent_hits"]]).sum()
            d = {"incoming": np.array([incoming]), "incoming_net": np.array([max(incoming - scal[sc["block"]], 0)])}
        if self.draw:  # draft 12: the next turn's numbers
            d["next_hand"] = t["next_hand"][self.draw_player_cols][None]
        orb = np.flatnonzero(t["orbs"][:, self.col["orbs"]["orb_id"]] != 0)  # draft 16: the orb slots (an empty one has Empty's id)
        d["orb_slots"] = np.array([orb.size])
        add("PLAYER", self._bag("PLAYER", scal[None], d, 1), cr=k["PLAYER_CREATURE"])
        frac["PLAYER"] = fraction(scal[sc["hp"]][None], scal[sc["max_hp"]][None])

        r = np.flatnonzero(mon[:, mc["monster_id"]] != 0)
        x = mon[r]
        d = {}
        if self.enc["hints"]:
            d = {"hp_block": x[:, mc["hp"]] + x[:, mc["block"]], "intent_total": x[:, mc["intent_dmg"]] * x[:, mc["intent_hits"]]}
        add("MONSTER", self._bag("MONSTER", x, d, r.size), cr=r + k["MONSTER_CREATURE_BASE"])
        frac["MONSTER"] = fraction(x[:, mc["hp"]], x[:, mc["max_hp"]])

        r = np.flatnonzero(t["cards"][:, cc["card_id"]] != 0)
        x = np.concatenate([t["cards"][r], t["cards_b"][r]], 1)
        cl, ccol = enum["loc"], self.card_col
        card_creature = None
        if self.enc["meta"]:  # a reward card's owner: its item (the group column, before the zeroing)
            item = x[:, ccol["group"]]
            card_creature = np.where((x[:, ccol["loc"]] == cl["OFFER_REWARD"]) & (item >= 0), item + k["ITEM_CREATURE_BASE"], 0)
        x[:, ccol["group"]] *= x[:, ccol["loc"]] == cl["GRID"]
        d, _ = self._content(x)
        d["pos"] = np.where(x[:, ccol["pos_known"]] != 0, x[:, ccol["pos"]] + 1, MISSING)
        if self.enc["meta"]:
            d["price"] = np.where(x[:, ccol["loc"]] == cl["OFFER_SHOP"], x[:, ccol["price"]], MISSING)
        if self.draw:  # draft 12: the odds as the rounded percent (`featurizer.draw_percent`)
            d["draw_odds"] = (t["cards_draw"][r][:, self.draw_card_cols] + self.draw_unit // 2) // self.draw_unit
        add("CARD", self._bag("CARD", x, d, r.size), cr=card_creature, sr=r + k["CARD_SRC_BASE"])

        r = np.flatnonzero(t["powers"][:, pw["power_id"]] != 0)
        x = t["powers"][r]
        owner = x[:, pw["owner"]]
        d = {"side": (owner > 0).astype(np.int64), "amount_neg": -x[:, pw["amount"]], "amount2_neg": -x[:, pw["amount2"]]}
        add("POWER", self._bag("POWER", x, d, r.size),
            cr=np.where(owner > 0, owner - 1 + k["MONSTER_CREATURE_BASE"], k["PLAYER_CREATURE"]))

        r = np.flatnonzero(t["relics"][:, rc["relic_id"]] != 0)
        add("RELIC", self._bag("RELIC", t["relics"][r], {}, r.size))

        r = np.flatnonzero(t["potions"][:, po["slot_exists"]] != 0)
        add("POTION", self._bag("POTION", t["potions"][r], {}, r.size), sr=r + k["POTION_SRC_BASE"])

        # Draft 16: one ORB token per orb slot, after the potions (`spec_data.TOKEN_ORDER`); the player's own, no source.
        add("ORB", self._bag("ORB", t["orbs"][orb], {"slot": orb + 1}, orb.size), cr=k["PLAYER_CREATURE"])

        mix: dict = {}
        if self.enc["meta"]:
            oc, mp = self.col["options"], self.col["map"]
            r = np.flatnonzero(t["options"][:, oc["kind"]] != 0)
            x = t["options"][r]
            reward = x[:, oc["kind"]] == enum["option_kind"]["REWARD"]
            add("OPTION", self._bag("OPTION", x, self._option_content(x), r.size),
                cr=np.where(reward, r + k["ITEM_CREATURE_BASE"], 0), sr=r + k["OPTION_SRC_BASE"])

        if self.paths:  # draft 11: the ROOM token (`paths` row 0; the root as no node without draft 15) wherever the map has a node
            if (t["map"][:, self.col["map"]["symbol"]] != 0).any():
                x = t["paths"][:1] if self.route else self._node_row(t["paths"][:1])
                sym = x[:, self.col["paths"]["symbol"]]
                burning = sym == self.emerald
                path = self._path(x)
                room_bags = tuple(v[None] for v in self._bags(t["bags"]))
                if self.route:
                    # Draft 15: the root's row is read as a node's (its symbol 0 and row 0 add no row), but its P(r) goes out
                    # as the root's own bag of rows (no row at a node), which `_embed` sums through the map room_root; at a
                    # node P(r) is the token's own, as before (`Featurizer.forward`).
                    root = self._is_root(x)[:, None]
                    c = np.clip(np.where(root, path, MISSING), self.root_lo, self.root_hi)
                    room_bags = (*room_bags, np.where(c > self.root_lo, c + self.root_off, 0))
                    path = np.where(root, MISSING, path)
                d = {"room_symbol": np.where(burning, self.emerald_as, sym), "burning": burning.astype(np.int64), "path": path}
                add("ROOM", self._bag("ROOM", x, d, 1))
                mix["ROOM"] = room_bags
        elif self.enc["meta"]:
            exists = t["map"][:, mp["symbol"]] != 0
            if self.enc["map_tokens"] == "map":  # at MAP decisions only
                exists &= scal[sc["decision_kind"]] == enum["decision_kind"]["MAP"]
            r = np.flatnonzero(exists)
            x = t["map"][r]
            boss = r == k["MAP_BOSS_ROW"]
            bits = lambda c: np.stack([(x[:, c] >> b) & 1 for b in range(3)], 1).reshape(r.size, 3)  # noqa: E731
            bx, by = k["MAP_BOSS_XY"]
            d = {
                "x1": np.where(boss, bx + 1, r % k["MAP_WIDTH"] + 1),
                "y1": np.where(boss, by + 1, r // k["MAP_WIDTH"] + 1),
                "edges": bits(mp["edges"]),
                "dyn": bits(mp["dyn"]),
            }
            if self.final:  # draft 10: the burning elite's node is an ELITE plus its flag
                burning = x[:, mp["symbol"]] == self.emerald
                x = x.copy()
                x[:, mp["symbol"]] = np.where(burning, self.emerald_as, x[:, mp["symbol"]])
                d["burning"] = burning.astype(np.int64)
            add("MAPNODE", self._bag("MAPNODE", x, d, r.size), sr=r + k["MAP_SRC_BASE"] if self.enc["map_src"] == "node" else None)

        a = np.flatnonzero(mk != 0)
        bags, cr, sr = self._action(t, a)
        add("ACTION", bags, cr=cr, sr=sr, act=a)
        return Tokens(types, idx, np.concatenate(creature), np.concatenate(src), np.concatenate(action), mix), frac

    # ---- the model (`sts_train.encoding.model`) ------------------------------------------------
    def _embed(self, tok: Tokens, frac: dict[str, np.ndarray]) -> np.ndarray:
        """``[L, d]``: each token's rows summed (row 0 is zero), plus the HP fraction's number on
        PLAYER and MONSTER, plus the type's mixer (`TokenEncoder._vectors`)."""
        out = np.empty((len(tok.types), self.d), dtype=np.float32)
        types = np.array(tok.types)
        for name in dict.fromkeys(tok.types):
            sel = np.flatnonzero(types == name)
            x = self.weight[np.stack([tok.idx[i] for i in sel])].sum(1, dtype=np.float32)
            if name in self.frac:
                knots = self.knots[name]
                v = frac[name].astype(np.float32)[:, None]
                phi = np.clip((v - knots[:-1]) / (knots[1:] - knots[:-1]), 0, 1)
                x = x + phi @ self.frac[name]
            if tok.mix and name in tok.mix:  # draft 11's bags: each bag's p-weighted sum, through its map
                ref, p, bag = tok.mix[name][:3]
                p32 = p.astype(np.float32)
                for j, b in enumerate(self.room_bags):
                    table = self.enc_table if self.bag_tables[j] == "E_encounter" else self.weight
                    on = (bag == j) & (ref > 0)  # the encoder's padding_idx 0: an unused entry adds nothing
                    v = np.zeros((ref.shape[0], self.d), dtype=np.float32)
                    for m in range(ref.shape[0]):
                        e = np.flatnonzero(on[m])
                        if e.size:
                            v[m] = (p32[m, e, None] * table[ref[m, e]]).sum(0, dtype=np.float32)
                    x = x + self.room_maps[b](v)
                if len(tok.mix[name]) > 3:  # draft 15: P(root)'s rows (none at a node: the zero vector), through the root's map
                    x = x + self.room_root(self.weight[tok.mix[name][3]].sum(1, dtype=np.float32))
            if self.mixer is not None:
                w, b, fc1, fc2 = self.mixer[name]
                x = x + fc2(gelu(fc1(layer_norm(x, w, b, self.eps))))
            out[sel] = x
        return out

    def _relations(self, tok: Tokens) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Spec §2.5's ``[L, L]`` indicators (`model.relations`): two different tokens of one
        creature; an action and its source row; two different actions of one source row."""
        c, s, act = tok.creature, tok.src, tok.action >= 0
        eye = np.eye(c.shape[0], dtype=bool)
        same = (c[:, None] == c[None, :]) & (c[:, None] > 0) & ~eye
        shared = (s[:, None] == s[None, :]) & (s[:, None] > 0)
        src = shared & (act[:, None] != act[None, :])
        sib = shared & act[:, None] & act[None, :] & ~eye
        return same.astype(np.float32), src.astype(np.float32), sib.astype(np.float32)

    def _block(self, blk: dict, x: np.ndarray, rel: tuple) -> np.ndarray:
        """A pre-norm block whose attention adds the relation bias (`model.Block.forward`)."""
        L, d, H = x.shape[0], self.d, self.heads
        qkv = blk["qkv"](layer_norm(x, *blk["ln1"], self.eps)).reshape(L, 3, H, d // H).transpose(1, 2, 0, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [H, L, d/H]
        same, src, sib = rel
        bias = same[None] * blk["same"][:, None, None] + src[None] * blk["src"][:, None, None]
        if blk["sib"] is not None:
            bias = bias + sib[None] * blk["sib"][:, None, None]
        s = (q @ k.transpose(0, 2, 1)) * np.float32(1.0 / math.sqrt(d // H)) + bias
        s = np.exp(s - s.max(-1, keepdims=True))
        p = s / s.sum(-1, keepdims=True)
        a = (p @ v).transpose(1, 0, 2).reshape(L, d)
        x = x + blk["proj"](a)
        return x + blk["fc2"](gelu(blk["fc1"](layer_norm(x, *blk["ln2"], self.eps))))

    def _policy_matrix(self, obs: dict) -> Linear:
        """The observation's ``W_pi`` (module docs "Per-group policy matrices"): the one shared matrix, or under kind3
        its group's (`model.TransformerAgent.groups`: group 0 where ``scalars.turn > 0``, else its decision kind's)."""
        if self.kind_group is None:
            return self.w_pi[0]
        scal, sc = self._table(obs, "scalars"), self.col["scalars"]
        if int(scal[sc["turn"]]) > 0:
            return self.w_pi[0]
        return self.w_pi[int(self.kind_group[int(np.clip(scal[sc["decision_kind"]], 0, self.kind_group.size - 1))])]

    def _readout(self, obs: dict, mask: np.ndarray | None, tower: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """The trunk's pass: the masked logits ``[256]``, the VALUE readout ``[d]`` V reads, and the one W reads: with
        the W tower (module docs) and ``tower`` the tower's output at the VALUE token (the tower's blocks over the
        trunk's normalised outputs, the same relations, no final LayerNorm: `model.TransformerAgent._stack_heads`);
        without a tower the trunk's own readout; None with a tower and ``tower`` False (the tower is not run)."""
        tok, frac = self.encode(obs, mask)
        x = self._embed(tok, frac)
        rel = self._relations(tok)
        for blk in self.blocks:
            x = self._block(blk, x, rel)
        out = layer_norm(x, *self.ln, self.eps)
        types = tok.types
        r = out[types.index("GLOBAL")]
        at_value = types.index("VALUE") if self.enc["value_token"] else types.index("GLOBAL")
        rv = out[at_value]
        sel = np.flatnonzero(tok.action >= 0)
        logits = np.full(self.actions, NEG, dtype=np.float32)
        logits[tok.action[sel]] = (self._policy_matrix(obs)(out[sel]) * r).sum(-1) / np.float32(math.sqrt(self.d))
        rw = rv
        if self.w_tower:
            rw = None
            if tower:
                y = out
                for blk in self.w_tower:
                    y = self._block(blk, y, rel)
                rw = y[at_value]
        return logits, rv, rw

    def _critic(self, fc1: Linear, fc2: Linear, rv: np.ndarray, obs: dict) -> float:
        """One critic's value of the readout ``rv``: its one head, or (``value_heads="kind"``) the
        head of the observation's decision kind (`model.TransformerAgent._critic`)."""
        v = fc2(gelu(fc1(rv)))
        if self.value_heads == "kind":
            kind = int(np.clip(self._table(obs, "scalars")[self.col["scalars"]["decision_kind"]], 0, self.n_heads - 1))
            return float(v[kind])
        return float(v[0])

    def forward_both(self, obs: dict, mask: np.ndarray | None = None) -> tuple[np.ndarray, float, float | None]:
        """``(masked logits [256] float32, V, W)`` of one observation: both critics at every row
        (``W`` None for an export without the macro critic; module docs)."""
        logits, rv, rw = self._readout(obs, mask, tower=self.w1 is not None)
        w = None if self.w1 is None else self._critic(self.w1, self.w2, rw, obs)
        return logits, self._critic(self.v1, self.v2, rv, obs), w

    def forward(self, obs: dict, mask: np.ndarray | None = None, stack: str | None = None) -> tuple[np.ndarray, float]:
        """``(masked logits [256] float32, value)`` of one observation (module docs): the value is
        the trainer's ``agent(obs, stack=stack)``: with two stacks routed by ``scalars.turn`` (V in
        combat, W out of it) unless ``stack`` names ``"macro"`` (W) or ``"combat"`` (V); with one
        stack V, and any ``stack`` but None is refused (`model.TransformerAgent.check_stack`)."""
        if stack not in (None, "macro", "combat"):
            raise ValueError(f"stack must be None, macro or combat, not {stack!r}")
        if self.w1 is None and stack is not None:
            raise ValueError(f"a one-stack export has one critic: stack must be None, not {stack!r}")
        if self.w1 is not None and stack is None:
            stack = "combat" if int(self._table(obs, "scalars")[self.col_turn]) > 0 else "macro"
        logits, rv, rw = self._readout(obs, mask, tower=stack == "macro")
        if stack == "macro":  # W: through the W tower where the export has one (`_readout`)
            return logits, self._critic(self.w1, self.w2, rw, obs)
        return logits, self._critic(self.v1, self.v2, rv, obs)

    def logits(self, obs: dict, mask: np.ndarray | None = None) -> np.ndarray:
        """The masked logits ``[256]`` (float32; ``-1e9`` where the mask is 0, as the trainer's
        `masked_logits`) of one observation (module docs): `forward`'s, without its critic (the logits
        read the trunk alone, so neither a critic's head nor the W tower runs)."""
        return self._readout(obs, mask)[0]

    def value(self, obs: dict, mask: np.ndarray | None = None, stack: str | None = None) -> float:
        """The value head's estimate (the head of the observation's decision kind; with two stacks
        the routed critic's, or ``stack``'s: `forward`)."""
        return self.forward(obs, mask, stack)[1]

    def greedy(self, obs: dict, mask: np.ndarray | None = None) -> int:
        """The greedy action (`greedy_action`: the lowest legal index within `TIE` of the max)."""
        return greedy_action(self.logits(obs, mask))

    @property
    def w_fit(self) -> dict | None:
        """A W fit's export's provenance (``agent.json``'s ``w_fit``: `sts_train.export_numpy --w-fit`, whose W is the
        logit of P(the run kills the Heart), valid at map selection screens; a win-probability V's: at a fight's turn
        starts, `fit_rows`), or None for a policy's export."""
        return self.cfg.get("w_fit")

    @property
    def fit_rows(self) -> str | None:
        """The rows a fit's export is valid at (``w_fit.rows``; module docs): ``"map_screen"`` (a W fit; an export from
        before the key) or ``"turn_start"`` (a win-probability V); None for a policy's export."""
        fit = self.w_fit
        return None if not fit else str(fit.get("rows") or "map_screen")

    def map_screen(self, obs: dict, mask: np.ndarray | None = None) -> bool:
        """Whether the observation is a **map selection screen** (`sts_train.search`'s module docs "The one room close"):
        out of combat (``scalars.turn`` 0), the decision kind MAP, a legal CHOOSE_OPTION action in the mask (one per
        reachable node, a corridor's one included); a done room's Proceed row (MAP with CONFIRM alone) is not one."""
        sc, col = self._table(obs, "scalars"), self.col["scalars"]
        if int(sc[col["turn"]]) != 0 or int(sc[col["decision_kind"]]) != int(self.enum["decision_kind"]["MAP"]):
            return False
        mk = np.asarray(obs["mask"] if mask is None else mask).reshape(-1)
        legal = np.flatnonzero(mk[: self.lay_verb.size] != 0)
        return bool((self.lay_verb[legal] == int(self.verb["CHOOSE_OPTION"])).any())

    def paths_cases(self, obs: dict, mask: np.ndarray | None = None) -> list[str]:
        """Draft 11's cases one observation exercises (`check_parity`'s ``paths`` coverage): a ROOM
        token (``room``), with the current node (``room_node``) or without one (``room_no_node``;
        ``neow`` at Neow, ``act_start`` from Act 2 on), in combat (``combat``), at a MAP decision
        (``map``) with a legal MAP option's destination (``map_dest``), in Act 4 (``act4``), the
        burning elite's node as the current one (``burning_here``) or a legal MAP option's
        destination (``burning_dest``), the current node's ``green_key`` value (``green_key_<v>``),
        each non-empty bag (``bag_<name>``); with Wing Boots' columns (``wing``) the flights to the
        burning elite where they mean something (``green_key`` 1 or 2) at the current node or a legal
        MAP option's destination (``flights_0``, ``flights_1``, ``flights_none``: more than
        ``flights_max``, 255) and a legal MAP option whose move spends a charge
        (``needs_wing_dest``). Under draft 15 (``route``) the root is read: a row 0 holding it is
        ``room_root`` (with ``neow`` or ``act_start`` as the no-node rows of the lower drafts; a zero row
        0 stays ``room_no_node``), and the rows whose route columns hold a number above 0 are named:
        the root's (``route_root``), the current node's (``route_node``), a legal MAP option's
        destination's (``route_dest``). Empty without draft 11."""
        if not self.paths:
            return []
        t = {name: self._table(obs, name) for name in ("scalars", "map", "paths", "bags", "options")}
        mk = np.asarray(obs["mask"] if mask is None else mask).reshape(-1)
        sc, pc, oc = self.col["scalars"], self.col["paths"], self.col["options"]
        kinds = self.enum["decision_kind"]
        out = []
        if not (t["map"][:, self.col["map"]["symbol"]] != 0).any():
            return out
        out.append("room")
        kind, act = int(t["scalars"][sc["decision_kind"]]), int(t["scalars"][sc["act"]])
        # (as the ROOM token reads it: the root, schema 1.26, is no node without draft 15)
        row0 = t["paths"][0] if self.route else self._node_row(t["paths"][:1])[0]
        root = self.route and bool(self._is_root(row0[None])[0])
        if row0[pc["exists"]] and not root:
            out.append("room_node")
            out.append(f"green_key_{int(row0[pc['green_key']])}")
            if row0[pc["symbol"]] == self.emerald:
                out.append("burning_here")
        else:
            out.append("room_root" if root else "room_no_node")
            if kind == kinds.get("NEOW"):
                out.append("neow")
            elif act >= 2:
                out.append("act_start")
        if self.route and (row0[self.route_cols] > 0).any():
            out.append("route_root" if root else "route_node")
        if int(t["scalars"][sc["turn"]]) > 0:
            out.append("combat")
        if kind == kinds.get("MAP"):
            out.append("map")
        legal = np.flatnonzero(mk != 0)
        rows = self.lay_src[legal][self.lay_verb[legal] == self.verb["CHOOSE_OPTION"]]
        rows = rows[(rows >= 0) & (rows + 1 < t["paths"].shape[0])]
        dest = rows[t["options"][rows, oc["kind"]] == self.enum["option_kind"]["MAP"]]
        if dest.size and t["paths"][dest + 1, pc["exists"]].any():
            out.append("map_dest")
            if (t["paths"][dest + 1, pc["symbol"]] == self.emerald).any():
                out.append("burning_dest")
            if self.wing and (t["paths"][dest + 1, pc["needs_wing"]] != 0).any():
                out.append("needs_wing_dest")
            if self.route and (t["paths"][dest + 1][:, self.route_cols] > 0).any():
                out.append("route_dest")
        if self.wing:  # the flights where they mean something: the current node and the legal MAP destinations
            nodes = np.concatenate([row0[None], t["paths"][dest + 1]])
            meant = (nodes[:, pc["exists"]] != 0) & np.isin(nodes[:, pc["green_key"]], self.green_key_meant)
            for f in np.unique(nodes[meant, pc["flights_to_burning"]]).tolist():
                out.append(f"flights_{f}" if f <= self.flights_max else "flights_none")
        if act == 4:
            out.append("act4")
        bc = self.col["bags"]
        for j, b in enumerate(self.room_bags):
            if (t["bags"][:, bc["bag"]] == j + 1).any():
                out.append(f"bag_{b}")
        return out


    def draw_cases(self, obs: dict) -> list[str]:
        """Draft 12's cases one observation exercises (`check_parity`'s ``draw``): a draw-pile row
        whose odds are strictly between 0 and 100 percent at some horizon (``odds_inner``), one at
        100 (``odds_full``), one at a public position (``odds_known``), the sampled hands' totals
        varying (``hand_varied``) or all equal (``hand_fixed``) in combat, a draw pile shorter than D
        (``reshuffle``), and out of combat, where both tables are zero (``out_of_combat``). Empty
        without draft 12."""
        if not self.draw:
            return []
        t = {name: self._table(obs, name) for name in ("scalars", "cards", "cards_b", "cards_draw", "next_hand")}
        sc, cc, nh = self.col["scalars"], self.col["cards"], self.col["next_hand"]
        if int(t["scalars"][sc["turn"]]) <= 0:
            return ["out_of_combat"]
        out = []
        draw = t["cards"][:, cc["loc"]] == self.enum["loc"]["DRAW"]
        pct = (t["cards_draw"][draw][:, self.draw_card_cols] + self.draw_unit // 2) // self.draw_unit
        if ((pct > 0) & (pct < 100)).any():
            out.append("odds_inner")
        if (pct == 100).any():
            out.append("odds_full")
        rows = np.concatenate([t["cards"], t["cards_b"]], 1)[draw]  # `card_col`'s columns
        if (rows[:, self.card_col["pos_known"]] != 0).any():
            out.append("odds_known")
        x = t["next_hand"]
        out.append("hand_varied" if x[nh["next_attack_min"]] < x[nh["next_attack_max"]] else "hand_fixed")
        if "draw_size" in sc and int(t["scalars"][sc["draw_size"]]) < int(x[nh["next_draw"]]):
            out.append("reshuffle")
        return out


# ---- parity with torch -------------------------------------------------------------------------
def check_parity(net: Net, path: str | Path) -> dict:
    """The net against torch on ``sts_train.export_numpy``'s parity vectors (``parity.npz``):
    per observation the largest ``|numpy - torch|`` over the legal logits, absolute and relative
    to ``max(1, max |torch logit|)``, and of the value; the logits off the mask (exactly -1e9);
    the greedy action (`greedy_action`) against torch's under the same rule (``greedy_mismatches``,
    which must be empty); the plain argmax's mismatches, each with torch's own gap between the two
    actions (ties between identical actions: module docs); per whole recorded episode, whether the
    net's greedy action is the recorded one at every decision. ``meta`` adds torch's own noise
    between its batched and one-at-a-time passes. The value is the routed one (`Net.forward`); with
    two stacks the vectors also carry both critics at every row (``value_v``, ``value_w``: torch's
    ``stack="combat"`` and ``stack="macro"`` passes), compared with `Net.forward_both`' (``v_worst_rel``,
    ``w_worst_rel``; ``critics_checked`` False when an export with W meets vectors without them,
    which `passed` refuses). The vectors' ``meta.ruled_out_kinds`` must be what the export's ``env_config``
    implies (`sts_train.export_numpy.ruled_out_kinds`; ValueError naming both). A W fit's export (``export_numpy --w-fit
    --parity-rows``: the vectors carry ``value_wnet``, `sts_train.wnet.load_wnet`'s logit of each row) also reports
    ``wnet``: W against it at every row and apart at the map selection screens (`Net.map_screen`) and at the rows in
    combat (``scalars.turn > 0``), which `passed` requires within the tolerance, with rows of the fit's own kind present
    (`Net.fit_rows`: map selection screens for a W fit, rows in combat for a win-probability V)."""
    with np.load(path) as z:
        vec = {k: z[k] for k in z.files}
    meta = json.loads(str(vec["meta"]))
    if "ruled_out_kinds" in meta:  # (vectors from before the key: nothing to compare)
        # (The release ships no exporter, sts_train.export_numpy: its `ruled_out_kinds` inline, eval's Match and
        # Keep rule for the run episodes the release's exports play.)
        sts = (net.cfg.get("env_config") or {}).get("sts") or {}
        want = ["MATCH_GAME"] if sts.get("match_game_auto", True) else []
        if sorted(meta["ruled_out_kinds"]) != sorted(want):
            raise ValueError(f"{path} rules out the kinds {meta['ruled_out_kinds']}, the export's env config {want} (another "
                             "export's vectors?)")
    tie = float(meta.get("tie", TIE))
    tables = [k[4:] for k in vec if k.startswith("obs.")]
    kinds = net.cfg["featurizer"]["enum"]["decision_kind"]
    kind_name = {code: name for name, code in kinds.items()}
    n = vec["logits"].shape[0]
    rel, absd, vdiff = np.zeros(n), np.zeros(n), np.zeros(n)
    critics = "value_v" in vec and "value_w" in vec
    if critics and not net.has_w:
        raise ValueError(f"{path} carries the macro critic W, the export has none (another export's vectors?)")
    critics = critics and net.has_w
    cdiff = {"v": np.zeros(n), "w": np.zeros(n)}
    # A W fit's export (`sts_train.export_numpy --w-fit`): its W against the fit's own torch pass (`load_wnet`) at every row,
    # reported apart at the map selection screens, the rows its W is for (`Net.map_screen`).
    wnet = "value_wnet" in vec and net.has_w
    wdiff, wabs, at_map, in_combat = np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    cases: dict[str, list[int]] = {}  # draft 11's cases (`Net.paths_cases`) -> the observations
    dcases: dict[str, list[int]] = {}  # draft 12's (`Net.draw_cases`)
    mine = np.zeros(n, dtype=np.int64)
    off_mask_ok = True
    greedy_mm, argmax_mm = [], []
    for i in range(n):
        obs = {t: vec["obs." + t][i] for t in tables}
        lg, v = net.forward(obs, obs["mask"])
        ref = vec["logits"][i]
        legal = obs["mask"] != 0
        absd[i] = np.abs(lg[legal].astype(np.float64) - ref[legal]).max()
        rel[i] = absd[i] / max(1.0, float(np.abs(ref[legal]).max()))
        vdiff[i] = abs(v - float(vec["value"][i])) / max(1.0, abs(float(vec["value"][i])))
        if critics:
            _, vv, ww = net.forward_both(obs, obs["mask"])
            for name, mine_c in (("v", vv), ("w", ww)):
                want = float(vec["value_" + name][i])
                cdiff[name][i] = abs(mine_c - want) / max(1.0, abs(want))
            if wnet:
                want = float(vec["value_wnet"][i])
                wabs[i] = abs(ww - want)
                wdiff[i] = wabs[i] / max(1.0, abs(want))
                at_map[i] = net.map_screen(obs, obs["mask"])
                in_combat[i] = int(net._table(obs, "scalars")[net.col_turn]) > 0
        off_mask_ok &= bool(np.all(lg[~legal] == NEG))
        for case in net.paths_cases(obs, obs["mask"]):
            cases.setdefault(case, []).append(i)
        for case in net.draw_cases(obs):
            dcases.setdefault(case, []).append(i)
        mine[i] = greedy_action(lg, tie)
        kind = kind_name.get(int(vec["kind"][i]))
        if mine[i] != greedy_action(ref, tie):
            greedy_mm.append({"index": i, "kind": kind, "numpy": int(mine[i]), "torch": greedy_action(ref, tie)})
        a, b = int(np.argmax(lg)), int(np.argmax(ref))
        if a != b:
            argmax_mm.append({"index": i, "kind": kind, "numpy": a, "torch": b, "torch_gap": float(ref[b] - ref[a])})
    per_kind = {}
    for code in sorted(set(vec["kind"].tolist())):
        sel = vec["kind"] == code
        per_kind[kind_name.get(code, str(code))] = {"n": int(sel.sum()), "worst_rel": float(rel[sel].max()), "worst_abs": float(absd[sel].max())}
    episodes = {}
    for s, src in enumerate(meta["sources"]):
        sel = (vec["source"] == s) & (vec["step"] >= 0)
        if sel.any():
            acts = np.asarray(src["actions"])[vec["step"][sel]]
            episodes[src["name"]] = {"decisions": int(sel.sum()), "ascension": src.get("ascension"), "seed": src.get("seed"),
                                     "reproduced": bool(np.all(mine[sel] == acts))}
    worst = int(np.argmax(rel))
    return {
        "n": n,
        "kinds": {k: v["n"] for k, v in per_kind.items()},
        "missing_kinds": meta.get("missing_kinds", []),
        # The kinds the export's rules of play keep from the agent (`sts_train.export_numpy.ruled_out_kinds`: MATCH_GAME
        # under Match and Keep by rule), which no parity episode can show; vectors from before the key: none.
        "ruled_out_kinds": meta.get("ruled_out_kinds", []),
        "worst_rel": float(rel.max()),
        "worst_abs": float(absd.max()),
        "worst_at": {"index": worst, "kind": kind_name.get(int(vec["kind"][worst]))},
        "median_rel": float(np.median(rel)),
        "value_worst_rel": float(vdiff.max()),
        "stacks": net.stacks,
        "critics_checked": bool(critics),
        # Whether the network's own critics were never refit (`search.untrained_critics`, pi3c10's): `passed` then reports
        # their float noise and does not judge it (nothing reads them: the display and the search take separate exports).
        "critics_unrefit": _critics_unrefit(net.cfg),
        "v_worst_rel": float(cdiff["v"].max()) if critics else None,
        "w_worst_rel": float(cdiff["w"].max()) if critics else None,
        # A W fit's export (or a win-probability V's): W against `load_wnet`'s logit, at every row, at the map selection
        # screens and at the rows in combat (None otherwise); ``fit_rows`` the rows the fit is for (`Net.fit_rows`).
        "wnet": {"rows": n, "worst_rel": float(wdiff.max()), "worst_abs": float(wabs.max()), "fit_rows": net.fit_rows,
                 "map_rows": int(at_map.sum()), "map_worst_abs": float(wabs[at_map].max()) if at_map.any() else None,
                 "map_median_abs": float(np.median(wabs[at_map])) if at_map.any() else None,
                 "combat_rows": int(in_combat.sum()), "combat_worst_abs": float(wabs[in_combat].max()) if in_combat.any() else None,
                 "combat_median_abs": float(np.median(wabs[in_combat])) if in_combat.any() else None} if wnet else None,
        "off_mask_ok": off_mask_ok,
        "tie": tie,
        "greedy_mismatches": greedy_mm,
        "argmax_mismatches": len(argmax_mm),
        "argmax_mismatch_max_torch_gap": max((m["torch_gap"] for m in argmax_mm), default=0.0),
        "episodes": episodes,
        "per_kind": per_kind,
        "torch_batch_noise_max": meta.get("torch_batch_noise_max"),
        "torch_batch_argmax_diff": meta.get("torch_batch_argmax_diff"),
        # Draft 11: per case, the observations and their worst relative logit and value differences;
        # whether the export reads Wing Boots' columns (its cases then include the flights).
        "wing": bool(net.wing),
        "route": bool(net.route),  # draft 15: the cases then name the root and the route numbers (`Net.paths_cases`)
        "policy_heads": net.policy_heads,
        "w_tower": len(net.w_tower),
        "paths": {c: {"n": len(ix), "worst_rel": float(rel[ix].max()), "worst_abs": float(absd[ix].max()),
                      "value_worst_rel": float(vdiff[ix].max())} for c, ix in sorted(cases.items())} if net.paths else None,
        # Draft 12: the same per case of `Net.draw_cases`.
        "draw": {c: {"n": len(ix), "worst_rel": float(rel[ix].max()), "worst_abs": float(absd[ix].max()),
                     "value_worst_rel": float(vdiff[ix].max())} for c, ix in sorted(dcases.items())} if net.draw else None,
    }


def _critics_unrefit(cfg: dict) -> bool:
    """Whether an export's own critics were never refit (`search.untrained_critics`: a policy-only fit)."""
    from .search import untrained_critics

    return untrained_critics(cfg) is not None


# The bound on a never-refit network's critics and routed value (`passed`): loose, past any float noise, so a NaN or a
# gross fault still fails.
UNREFIT_TOL = 1e-2


def passed(report: dict, tol: float = 1e-4) -> bool:
    """`check_parity`'s verdict: logits and values within ``tol`` (relative), the mask exact, every
    greedy action torch's, every recorded episode reproduced; with two stacks both critics checked
    at every row and within ``tol``; for a W fit's export (``wnet``) its W within ``tol`` of `load_wnet`'s
    logit at every row, map selection screens among the rows (a win-probability V's, ``fit_rows`` ``"turn_start"``: rows
    in combat among them). **A network whose own critics were never refit** (``critics_unrefit``: pi3c10's; the user,
    2026-12-03) has its critics and its routed value judged only against the loose `UNREFIT_TOL` (a NaN or a gross fault
    fails): nothing reads them, and their float noise crosses ``tol`` on some machines (pi3c10's W 1.76e-4 on Linux
    x86_64, 9.5e-5 on the Mac); its logits, mask, greedy actions and episodes are judged as every network's."""
    two = report.get("stacks", "one") != "one"
    ctol = UNREFIT_TOL if report.get("critics_unrefit") else tol  # (NaN compares false: it fails either way)
    critics_ok = not two or (report.get("critics_checked") and report["v_worst_rel"] <= ctol
                             and report["w_worst_rel"] <= ctol)
    wn = report.get("wnet")
    own_rows = "combat_rows" if (wn or {}).get("fit_rows") == "turn_start" else "map_rows"
    critics_ok = critics_ok and (wn is None or (wn["worst_rel"] <= tol and wn[own_rows] > 0))
    return bool(report["worst_rel"] <= tol and report["value_worst_rel"] <= ctol and report["off_mask_ok"]
                and critics_ok
                and not report["greedy_mismatches"] and all(e["reproduced"] for e in report["episodes"].values()))


def main(argv: list[str] | None = None) -> int:
    """``python -m sts_bridge.net DIR [PARITY]``: `check_parity` of the export in DIR against
    DIR/parity.npz (or PARITY), printed as JSON; exit 0 when it `passed`, else 1."""
    import sys

    args = sys.argv[1:] if argv is None else argv
    if not args:
        print(main.__doc__)
        return 2
    net = Net.load(args[0])
    report = check_parity(net, args[1] if len(args) > 1 else Path(args[0]) / "parity.npz")
    print(json.dumps(report, indent=1))
    return 0 if passed(report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
