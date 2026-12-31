# -*- coding: utf-8 -*-
"""Weight average of the second run's model with the first run's, chosen on validation positions only (no match result).

python tools/average.py <second.pt> <first.pt> <out.pt> [--val etiket_val_d10.npz]

(1 - a) * second + a * first for a in 0, 0.15, 0.3, 0.5; the lowest mean winning-chance lost (tools/pismanlik.py, depth-10 labels from
`python tools/etiket_hepsi.py val 10000 10 etiket_val_d10.npz`) wins, ties go to the smaller a."""
import argparse
import os
import sys

sys.dont_write_bytecode = True
BURA = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(BURA), BURA]

import numpy as np  # noqa: E402
import torch  # noqa: E402

import mert_sonsuz as M  # noqa: E402
import pismanlik as S  # noqa: E402


def regret(model, P, Mt, L, Q, dev):
    sec = []
    with torch.no_grad():
        for i in range(0, len(P), 1000):
            p, m, lg = (torch.from_numpy(x[i:i + 1000].astype(np.int64)).to(dev) for x in (P, Mt, L))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):   # bf16 is very slow on most CPUs
                pol = model(p, m, lg)[0]
            sec.append(pol.float().masked_fill(~torch.from_numpy(Q[i:i + 1000] >= 0).to(dev), -1e4).argmax(-1).cpu())
    return S.olcu(Q, torch.cat(sec).numpy(), slice(None))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("second")
    ap.add_argument("first")
    ap.add_argument("out")
    ap.add_argument("--val", default="etiket_val_d10.npz")
    ap.add_argument("--cpu", action="store_true", help="evaluate on the CPU even if a GPU is present")
    a = ap.parse_args()
    dev = torch.device("cpu" if a.cpu else "cuda" if torch.cuda.is_available() else "cpu")
    A, B = (torch.load(x, map_location=dev, weights_only=True) for x in (a.second, a.first))
    model = M.MertSonsuz().to(dev).eval()
    P, Mt, L, Q = S.yukle(os.path.abspath(a.val))
    results = []
    for w in (0.0, 0.15, 0.3, 0.5):
        model.load_state_dict({k: (1 - w) * A["model"][k] + w * B["model"][k] for k in A["model"]})
        o = regret(model, P, Mt, L, Q, dev)
        results.append((round(o[0], 3), w))
        print(f"a={w}: mean winning-chance lost {o[0]:.3f} | big errors {o[1]:.2f}%", flush=True)
    w = min(results)[1]
    torch.save(dict(A, model={k: (1 - w) * A["model"][k] + w * B["model"][k] for k in A["model"]}), a.out)
    print(f"chosen a={w} -> {a.out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
