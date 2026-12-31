"""Re-test selected discoveries on new, paired futures from the same public states."""

import gzip

import torch
from sts_env import train_seed

from scripts.silent_futures import restore
from scripts.silent_oracle import ROOT, Pilot, play, read


# Draws are independent of game seeds. The true future is never passed to play().
def contrasts():
    for name, src, t, actions, repeats in [
        ("opening", "train", 29, [123, 240], 64),
        ("trade", "cards1", 891, [122, 123], 64),
        ("heart", "cards1", 1275, [50, 29], 256),
    ]:
        r = next(
            x
            for x in read(ROOT / (src + ".gz"))
            if x["index"] == 253 and (src == "train" or x["floor"] == 56)
        )
        assert r["actions"][t] == actions[0]
        current = restore(r, t)
        for j in range(repeats):
            world = current.copy()
            world.determinize(int(train_seed(918317, t, j)))
            for m in actions:
                yield {"case": name, "world": j, "pick": m, "actions": r["actions"][:t]}, world, m


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    pilot = Pilot(list(range(1, 161)))
    with gzip.open(ROOT / "contrasts.gz", "wt", encoding="utf8") as stream:
        play(pilot, contrasts(), stream)


if __name__ == "__main__":
    main()
