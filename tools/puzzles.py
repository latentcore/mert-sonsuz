# -*- coding: utf-8 -*-
"""DeepMind's 10,000 searchless-chess puzzles with their counting rule: every solver move of the line must match,
and any mate counts. The first move of each line is the opponent's.

  python tools/puzzles.py --download                 fetch puzzles.csv (4.7 MB, DeepMind) into dm_puzzles/
  python tools/puzzles.py mert.pt [--out results/x.json]      our model (module from MERT, default mert_sonsuz)
  python tools/puzzles.py 9m [--ema] [--out ...]              DeepMind's published 9M, our port (paper: 88.9%)

DM_PUZZLES=<path> uses a copy of puzzles.csv kept elsewhere.
"""
import argparse
import csv
import io
import json
import os
import sys
import time
import urllib.request

sys.dont_write_bytecode = True
BURA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BURA)

URL = "https://storage.googleapis.com/searchless_chess/data/puzzles.csv"
YOL = os.environ.get("DM_PUZZLES", os.path.join(BURA, "dm_puzzles", "puzzles.csv"))
BATCH = 512


def download():
    os.makedirs(os.path.dirname(YOL), exist_ok=True)
    if not os.path.isfile(YOL):
        print("downloading", URL, flush=True)
        urllib.request.urlretrieve(URL, YOL + ".part")
        os.replace(YOL + ".part", YOL)
    print("ready:", YOL, flush=True)


def load(n=0):
    import chess.pgn

    with open(YOL, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows[: n or len(rows)]:
        board = chess.pgn.read_game(io.StringIO(r["PGN"])).end().board()
        out.append(dict(rating=int(r["Rating"]), board=board, moves=r["Moves"].split(" "), ok=None))
    return out


def solve(choose, puzzles):
    """choose(boards) -> one move per board. Walks all lines in parallel."""
    step, t = 0, time.time()
    while any(p["ok"] is None for p in puzzles):
        open_ = [p for p in puzzles if p["ok"] is None]
        for p in open_:
            p["board"].push_uci(p["moves"][step])                      # the opponent's move
        todo = []
        for p in open_:
            if step + 1 >= len(p["moves"]):
                p["ok"] = True
            else:
                todo.append(p)
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            for p, m in zip(chunk, choose([p["board"] for p in chunk])):
                p["board"].push(m)
                if m.uci() != p["moves"][step + 1]:
                    p["ok"] = p["board"].is_checkmate()
                elif step + 2 >= len(p["moves"]):
                    p["ok"] = True
        step += 2
        print(f"move {step // 2} | open {sum(p['ok'] is None for p in puzzles):,} | {time.time() - t:.0f} s", flush=True)
    return time.time() - t


def report(puzzles):
    buckets = {}
    for p in puzzles:
        k = f"{p['rating'] // 500 * 500}-{p['rating'] // 500 * 500 + 499}"
        ok, total = buckets.get(k, (0, 0))
        buckets[k] = (ok + bool(p["ok"]), total + 1)
    n, ok = len(puzzles), sum(bool(p["ok"]) for p in puzzles)
    table = {k: dict(solved=v[0], total=v[1]) for k, v in sorted(buckets.items(), key=lambda kv: int(kv[0].split("-")[0]))}
    return dict(puzzles=n, solved=ok, accuracy=ok / n, by_rating=table)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="checkpoint of our model, or 9m")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--ema", action="store_true", help="9M only: use the EMA weights")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.download:
        download()
    if not a.model:
        return

    import torch
    import mac
    import rakip9m as R

    dev = torch.device("cuda")
    puzzles = load(a.n)
    if a.model.lower() == "9m":
        path = R.AGIRLIK + ("_ema" if a.ema else "")
        net = R.Dokuz(path).to(dev).eval()
        name = "DeepMind 9M (published " + ("EMA " if a.ema else "") + "weights, our port)"

        def choose(boards):
            return mac.dokuz_hamleler(net, boards, dev, False)
    else:
        M = mac.M
        net = M.MertSonsuz().to(dev).eval()
        net.load_state_dict(torch.load(a.model, map_location=dev, weights_only=True)["model"])
        name = f"{M.__name__} ({os.path.basename(a.model)})"

        def choose(boards):
            return mac.bizim_hamleler(net, boards, dev, M)

        sample = [p["board"] for p in puzzles[:100]]
        diff = sum(x != M.hamle_sec(net, b, dev) for x, b in zip(choose(sample), sample))
        print(f"batched vs single move choice: {diff}/{len(sample)} differ", flush=True)

    seconds = solve(choose, puzzles)
    r = dict(model=name, rule="DeepMind: whole line, any mate counts", seconds=round(seconds), **report(puzzles))
    print(f"RESULT {name}: {r['solved']:,}/{r['puzzles']:,} = {100 * r['accuracy']:.2f}%", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(r, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
