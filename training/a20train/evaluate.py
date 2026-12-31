"""Play whole A20H runs greedily with a checkpoint, on fixed seeds, without help or look-ahead."""

import argparse
import time
from pathlib import Path

from .common import Greedy, device_of, dump, fast16, load, load_net, make_env, summary

FINAL = 88002


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument(
        "--seed", type=int, default=88001, help="88001: selection. 88002: the final exam, once"
    )
    p.add_argument("--runs", type=int, default=1024)
    p.add_argument("--final", action="store_true", help="needed for seed 88002")
    p.add_argument("--raw", action="store_true", help="the last weights in place of their average")
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.seed == FINAL and not a.final:
        raise SystemExit(
            "Seed 88002 is the final exam: choose the network on 88001 first, then add --final"
        )
    if a.output.exists():
        raise SystemExit(f"{a.output} exists")
    device = device_of(a.device)
    character = load(a.checkpoint, "cpu")["args"]["character"]
    env = make_env(1, 1, character, 1)
    net, tables, record = load_net(a.checkpoint, env, device, fast16(device), a.raw)
    begin = time.time()
    rows = Greedy(net, tables, character, device, a.envs, a.threads).play(a.seed, range(a.runs))
    dump(a.output, rows)
    print(
        {
            "decisions_trained": record["decisions"],
            **summary(rows),
            "seconds": round(time.time() - begin),
        }
    )


if __name__ == "__main__":
    main()
