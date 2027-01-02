"""How fast this machine trains each network, and how long the comparison would take.

--compare also runs it with --no-fast, the way before the passes were sorted by length.
"""

import tempfile

import torch

from .common import ARCHS
from .train import Trainer, parser


def main():
    p = parser()
    p.add_argument("--archs", nargs="+", choices=ARCHS, default=list(ARCHS))
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--compare", action="store_true", help="with --no-fast first, then with --fast")
    a = p.parse_args()
    a.eval_every, a.print_every, a.resume = 0, 10**9, False
    target = a.decisions
    ways = (False, True) if a.compare else (a.fast,)
    for arch, fast in [(arch, fast) for arch in a.archs for fast in ways]:
        with tempfile.TemporaryDirectory() as d:
            a.arch, a.fast, a.output = arch, fast, d
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            t = Trainer(a)
            rows = []
            t.log = rows.append
            t.run(a.updates + 1)
            rows = [r for r in rows if "learn" in r][1:]  # the first pass also warms caches up
            n = sum(r["rows"] for r in rows)
            collect, learn = sum(r["collect"] for r in rows), sum(r["learn"] for r in rows)
            rate = n / (collect + learn)
            memory = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
            print(
                f"{arch}{'' if fast else ' --no-fast'}: {sum(x.numel() for x in t.net.parameters()):,} weights, {rate:,.0f} decisions/s "
                f"(play {n / collect:,.0f}/s, learn {n / learn:,.0f}/s), {memory:.1f} GB, "
                f"{target / rate / 3600:.1f} h for {target:,}",
                flush=True,
            )
            del t


if __name__ == "__main__":
    main()
