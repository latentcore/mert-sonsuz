# -*- coding: utf-8 -*-
"""DeepMind's published searchless methods, re-implemented to be trained on our data in our time budget
(RULES.md, test B). Tokenizer, network and move rules follow google-deepmind/searchless_chess (Apache 2.0);
data, schedule and training loop are ours.

  python rakip_dm.py --train R1 --butce 300 --ckpt rival_R1.pt        (arms R1..R4, see ARMS)
  MERT=rakip_dm KARSI=rakip_dm:<ckpt> python mac.py <ckpt> <name>     arm against arm
  KARSI=rakip_dm:<ckpt> python mac.py <our ckpt> <name>               our model against an arm
"""
import argparse
import math
import os
import sys
import time

sys.dont_write_bytecode = True
BURA = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BURA)

import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import mert_sonsuz as ours  # noqa: E402  (Muon, mirror table, HL-Gauss table)
import rakip9m as R  # noqa: E402  (FEN characters and DeepMind's action vocabulary)

TB = ours.TB
STOCKFISH = ours.STOCKFISH
VERI = ours.VERI
DUZ = ours.DUZ
ACTIONS = len(R.HAMLE)

ARMS = {  # d, target and optimizer of each arm; 8 layers and 8 heads everywhere
    "R1": dict(d=256, target="value", opt="adam", lr=1e-4),
    "R2": dict(d=256, target="value", opt="adam", lr=6e-4),
    "R3": dict(d=144, target="value", opt="muon", lr=6e-3),
    "R4": dict(d=136, target="move", opt="muon", lr=6e-3),
}


# ------------------------------------------------------------------ tokens (DeepMind's FEN tokenizer on the GPU)
_ORDER = [(7 - r) * 8 + f for r in range(8) for f in range(8)]       # FEN order: rank 8 to rank 1, files a to h
_PIECE = [R.HI[c] for c in ".PNBRQKpnbrqk"]                         # our piece ids 0..12


class Tokenizer:
    def __init__(self, dev):
        t = lambda x: torch.tensor(x, dtype=torch.long, device=dev)
        self.order, self.piece = t(_ORDER), t(_PIECE)
        self.castle = t([R.HI[c] for c in "KQkq"])
        self.files = t([R.HI["."]] + [R.HI[c] for c in "abcdefgh"])
        self.dot, self.w, self.six = R.HI["."], R.HI["w"], R.HI["6"]
        self.clocks = t([R.HI[c] for c in "0..1.."])                # halfmove 0, fullmove 1 (our data has no clocks)

    def __call__(self, p, castle, ep):
        """p (B,64) canonical pieces, castle (B,4) rights, ep (B,) en passant file+1 or 0 → (B,78) with BOS."""
        B = p.shape[0]
        present = castle > 0
        order = torch.argsort((~present).to(torch.int8), dim=1, stable=True)
        rights = self.castle[order]
        rights = torch.where(torch.arange(4, device=p.device) < present.sum(1, keepdim=True), rights, self.dot)
        epk = torch.stack((self.files[ep], torch.where(ep > 0, self.six, self.dot)), dim=1)
        bos = torch.zeros(B, 1, dtype=torch.long, device=p.device)
        side = torch.full((B, 1), self.w, dtype=torch.long, device=p.device)
        return torch.cat((bos, side, self.piece[p[:, self.order]], rights, epk, self.clocks.expand(B, 6)), dim=1)


def encode(board):
    """Canonical (side to move = white) pieces, castling rights and en passant file of a python-chess board."""
    flip = board.turn == chess.BLACK
    p = bytearray(64)
    for sq, piece in board.piece_map().items():
        own = piece.color == board.turn
        p[sq ^ 56 if flip else sq] = piece.piece_type + (0 if own else 6)
    rights = board.clean_castling_rights()
    mine, theirs = (7, 0) if flip else (0, 7)
    castle = [int(bool(rights & chess.BB_SQUARES[8 * r + f])) for r, f in ((mine, 7), (mine, 0), (theirs, 7), (theirs, 0))]
    ep = 0
    if board.ep_square is not None and board.has_legal_en_passant():
        ep = chess.square_file(board.ep_square) + 1
    return p, castle, ep


def encode_many(boards, dev):
    enc = [encode(b) for b in boards]
    p = torch.from_numpy(np.frombuffer(b"".join(bytes(e[0]) for e in enc), dtype=np.uint8).reshape(-1, 64).copy())
    castle = torch.tensor([e[1] for e in enc], dtype=torch.long)
    ep = torch.tensor([e[2] for e in enc], dtype=torch.long)
    return p.to(dev).long(), castle.to(dev), ep.to(dev)


def action_id(move, flip):
    if flip:
        move = chess.Move(move.from_square ^ 56, move.to_square ^ 56, promotion=move.promotion)
    return R.HAMLE[move.uci()]


# ------------------------------------------------------------------ network (DeepMind's decoder, last position read)
def _linear(a, b, bias=False):
    m = nn.Linear(a, b, bias=bias)
    s = 1.0 / math.sqrt(a)
    nn.init.trunc_normal_(m.weight, 0.0, s, -2 * s, 2 * s)       # Haiku defaults
    if bias:
        nn.init.zeros_(m.bias)
    return m


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.explicit = (d // heads) % 2 == 1                    # odd head size (R4: 17), see forward
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (_linear(d, d) for _ in range(4))
        self.w1, self.w2, self.w3 = _linear(d, 4 * d), _linear(d, 4 * d), _linear(4 * d, d)

    def forward(self, x):
        B, T, d = x.shape
        y = self.n1(x)
        q, k, v = (f(y).view(B, T, self.heads, d // self.heads).transpose(1, 2) for f in (self.q, self.k, self.v))
        if self.explicit:
            # torch 2.6 + torch.compile: with an odd head size the compiled attention backward returns NaN, so the
            # same softmax attention is written out.
            z = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1).to(v.dtype) @ v
        else:
            z = F.scaled_dot_product_attention(q, k, v)
        x = x + self.o(z.transpose(1, 2).reshape(B, T, d))
        y = self.n2(x)
        return x + self.w3(F.silu(self.w1(y)) * self.w2(y))


class Net(nn.Module):
    def __init__(self, d, target, layers=8, heads=8):
        super().__init__()
        self.d, self.target = d, target
        self.tok = nn.Embedding(ACTIONS, d)                      # one table for FEN characters and moves
        self.pos = nn.Embedding(79, d)
        nn.init.trunc_normal_(self.tok.weight, 0.0, 0.02, -0.04, 0.04)
        nn.init.trunc_normal_(self.pos.weight, 0.0, 1.0, -2.0, 2.0)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.nf = nn.LayerNorm(d)
        self.head = _linear(d, 128 if target == "value" else ACTIONS, bias=True)

    def forward(self, tokens):
        x = self.tok(tokens) * math.sqrt(self.d) + self.pos.weight[: tokens.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.head(self.nf(x[:, -1]))


# ------------------------------------------------------------------ data (same positions and targets as our model)
class Data:
    def __init__(self, split, dev, shards=11):
        root = os.path.join(VERI, split)
        parts = sorted(os.path.join(root, x) for x in os.listdir(root) if x.startswith("shard_"))[:shards]
        fixed = {s: os.path.join(DUZ, split, os.path.basename(s)) for s in parts}
        parts += sorted(os.path.join(DUZ, split, x) for x in os.listdir(os.path.join(DUZ, split)) if x.startswith("ek_"))
        P, M, B, V = [], [], [], []
        for s in parts:
            load = lambda name, d: np.load(os.path.join(d, name + ".npy"))
            t = fixed.get(s, s)                                   # targets with the castling fix
            pv, w = load("pv_ids", t), load("pv_w", t)
            P.append(load("pieces", s))
            M.append(load("meta", s))
            B.append(pv[np.arange(len(pv)), w.argmax(1)])
            V.append(load("value_level", t))
        put = lambda a, ty: torch.from_numpy(np.concatenate(a).astype(ty)).to(dev)
        self.P, self.M, self.B, self.V = put(P, np.int8), put(M, np.int8), put(B, np.int16), put(V, np.int16)
        self.n = len(self.B)

    def batch(self, idx, mirror_table=None):
        p, m, best = self.P[idx].long(), self.M[idx].long(), self.B[idx].long()
        castle, ep = m[:, 1:5], m[:, 5]
        if mirror_table is not None:                              # a↔h mirror where no castling right remains
            f = (castle.sum(1) == 0) & (torch.rand(len(p), device=p.device) < 0.5)
            ters = torch.arange(64, device=p.device) ^ 7
            p = torch.where(f[:, None], p[:, ters], p)
            ep = torch.where(f & (ep > 0), 9 - ep, ep)
            best = torch.where(f, mirror_table[best], best)
        return p, castle, ep, best, self.V[idx].long()


# ------------------------------------------------------------------ training
class Loss(nn.Module):
    def __init__(self, net, dev):
        super().__init__()
        self.net = net
        self.register_buffer("table", ours.build_hl_gauss_table(128).to(dev), persistent=False)

    def forward(self, tokens, value, move):
        out = self.net(tokens).float()
        if self.net.target == "value":
            return -(self.table[value] * F.log_softmax(out, -1)).sum(-1).mean()
        return F.cross_entropy(out, move)


@torch.no_grad()
def validate(net, val, tok, our2dm, n=20000):
    total = 0.0
    centers = (torch.arange(128, device=val.P.device) + 0.5) / 128
    for i in range(0, n, 1000):
        p, castle, ep, best, v = val.batch(torch.arange(i, i + 1000, device=val.P.device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(tok(p, castle, ep))
        if net.target == "value":
            total += float((out.float().softmax(-1) @ centers - v.float() / 1023).abs().sum())
        else:
            total += float((out.argmax(-1) == our2dm[best]).sum())
    return total / n


def train(a):
    cfg = ARMS[a.train]
    dev = torch.device("cuda")
    torch.manual_seed(1)
    t = time.time()
    data, val = Data("train", dev), Data("val", dev)
    print(f"data on GPU: {data.n:,} + {val.n:,} positions, {time.time() - t:.0f} s", flush=True)
    net, ema = Net(cfg["d"], cfg["target"]).to(dev), Net(cfg["d"], cfg["target"]).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.eval()
    params = sum(p.numel() for p in net.parameters())
    micro = 512 if cfg["d"] >= 256 else a.batch                  # the 9M shape at 1,024 does not fit in 8 GB
    print(f"arm {a.train}: {cfg} | {params:,} parameters | batch {a.batch} (forward {micro}) | {a.butce:.0f} s", flush=True)
    tok = Tokenizer(dev)
    our2dm = torch.tensor([R.HAMLE.get(u, -1) for u in TB.MOVE_VOCAB], dtype=torch.long, device=dev)
    mirror = ours.hamle_tablolari()[2].to(dev)
    if cfg["opt"] == "adam":
        adam, muon = torch.optim.Adam(net.parameters(), lr=cfg["lr"], fused=True), None
    else:
        mu = [p for n, p in net.named_parameters() if p.dim() == 2 and n.startswith("blocks.")]
        rest = [p for p in net.parameters() if all(p is not q for q in mu)]
        decay = [p for p in rest if p.dim() == 2]
        adam = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                                  {"params": [p for p in rest if p.dim() != 2], "weight_decay": 0.0}],
                                 lr=cfg["lr"], betas=(0.9, 0.95), fused=True)
        muon = ours.Muon(mu)
    step_fn = torch.compile(Loss(net, dev))
    ps, es = list(net.parameters()), list(ema.parameters())
    perm = torch.randperm(data.n, device=dev)
    at, s, t0 = 0, 0, time.time()
    while True:
        k = (time.time() - t0) / a.butce
        if k >= 1 or (a.steps and s >= a.steps):
            break
        c = min(1.0, max((s + 1) / 400, k / 0.05))                # warmup capped at 5% of the budget
        if k > 0.08:
            c *= 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (k - 0.08) / 0.92))
        lr = cfg["lr"] * c
        if at + a.batch > data.n:
            perm, at = torch.randperm(data.n, device=dev), 0
        p, castle, ep, best, v = data.batch(perm[at:at + a.batch], mirror)
        at += a.batch
        tokens, move = tok(p, castle, ep), our2dm[best]
        loss = 0.0
        for i in range(0, a.batch, micro):                          # accumulated: the same update as one batch
            with torch.autocast("cuda", dtype=torch.bfloat16):
                part = step_fn(tokens[i:i + micro], v[i:i + micro], move[i:i + micro]) * (micro / a.batch)
            part.backward()
            loss = loss + part.detach()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        for g in adam.param_groups:
            g["lr"] = lr
        adam.step()
        if muon is not None:
            muon.step(lr)
        for q in ps:
            q.grad = None
        s += 1
        with torch.no_grad():
            if k < 0.15:
                torch._foreach_copy_(es, ps)
            else:
                torch._foreach_lerp_(es, ps, 0.002)
        if s == 1:
            torch.cuda.synchronize()
            print(f"first step (compile) {time.time() - t0:.0f} s", flush=True)
            t0 = time.time()                                       # compile time is not part of the budget
        elif s % 100 == 0:
            torch.cuda.synchronize()
            print(f"step {s} | {time.time() - t0:.0f}/{a.butce:.0f} s | loss {float(loss):.3f} | "
                  f"{s * a.batch / 1e6:.2f}M positions | {(s - 1) * a.batch / (time.time() - t0):,.0f} positions/s | "
                  f"VRAM {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    torch.cuda.synchronize()
    score = validate(ema, val, tok, our2dm)
    name = "value error" if cfg["target"] == "value" else "best-move top-1"
    torch.save(dict(model=ema.state_dict(), arm=a.train, config=cfg, steps=s, positions=s * a.batch, val=score), a.ckpt)
    print(f"RESULT {a.train}: {s * a.batch:,} positions | val {name} {score:.4f} | {params:,} parameters | {a.ckpt}", flush=True)
    if a.steps:
        print(f"VRAM {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)


# ------------------------------------------------------------------ playing (the interface mac.py uses)
def yukle(path, dev):
    k = torch.load(path, map_location=dev, weights_only=True)
    net = Net(k["config"]["d"], k["config"]["target"]).to(dev).eval()
    net.load_state_dict(k["model"])
    return net


_TOK = {}


@torch.no_grad()
def _forward(net, p, castle, ep, chunk=4096):
    dev = p.device
    tok = _TOK.get(dev) or _TOK.setdefault(dev, Tokenizer(dev))
    out = []
    for i in range(0, len(p), chunk):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out.append(net(tok(p[i:i + chunk], castle[i:i + chunk], ep[i:i + chunk])).float())
    return torch.cat(out)


@torch.no_grad()
def hamleler(net, boards, dev):
    """One move per board, by DeepMind's engine rule for the arm's target."""
    if net.target == "move":                                      # behaviour cloning: most likely legal move
        logits = _forward(net, *encode_many(boards, dev)).cpu()
        out = []
        for b, row in zip(boards, logits):
            legal = list(b.legal_moves)
            ids = [action_id(m, b.turn == chess.BLACK) for m in legal]
            out.append(legal[int(row[ids].argmax())])
        return out
    moves, children, fixed, spans = [], [], {}, []               # state value: every child, value flipped
    for b in boards:
        legal = list(b.legal_moves)
        start = len(children)
        for m in legal:
            b.push(m)
            if not any(b.generate_legal_moves()):                 # mate or stalemate: exact value
                fixed[len(children)] = 1.0 if b.is_check() else 0.5
            elif b.is_insufficient_material():
                fixed[len(children)] = 0.5
            elif b.halfmove_clock >= 7 and (b.is_fivefold_repetition() or b.can_claim_threefold_repetition()):
                fixed[len(children)] = 0.5                        # DeepMind's repetition setting
            children.append(encode(b))
            b.pop()
        moves.append(legal)
        spans.append((start, len(children)))
    p = torch.from_numpy(np.frombuffer(b"".join(bytes(e[0]) for e in children), dtype=np.uint8).reshape(-1, 64).copy())
    castle = torch.tensor([e[1] for e in children], dtype=torch.long)
    ep = torch.tensor([e[2] for e in children], dtype=torch.long)
    logits = _forward(net, p.to(dev).long(), castle.to(dev), ep.to(dev))
    centers = (torch.arange(128, device=dev) + 0.5) / 128
    score = (1.0 - logits.softmax(-1) @ centers).cpu()
    for i, v in fixed.items():
        score[i] = v
    return [legal[int(score[i:j].argmax())] for legal, (i, j) in zip(moves, spans)]


# ------------------------------------------------------------------ self test (CPU)
def self_test():
    import random

    rng = random.Random(0)
    tok = Tokenizer(torch.device("cpu"))
    boards, b = [], chess.Board()
    while len(boards) < 4000:
        if b.is_game_over() or b.ply() > 160:
            b = chess.Board()
        boards.append(b.copy(stack=False))
        b.push(rng.choice(list(b.legal_moves)))
    p, castle, ep = encode_many(boards, torch.device("cpu"))
    got = tok(p, castle, ep)
    for i, x in enumerate(boards):
        P, M, flip = TB.encode_position(ours.duz_tahta(x))
        assert np.array_equal(P, p[i].numpy()) and list(M[1:5]) == castle[i].tolist() and int(M[5]) == int(ep[i]), x.fen()
        view = x.mirror() if flip else x.copy(stack=False)
        view.halfmove_clock, view.fullmove_number = 0, 1
        assert got[i].tolist() == [0] + R.jetonla(view.fen()), x.fen()
        for m in x.legal_moves:
            assert action_id(m, x.turn == chess.BLACK) >= 0
    print(f"{len(boards)} positions: tokens match DeepMind's tokenizer and our training encoding", flush=True)
    for arm, cfg in ARMS.items():
        net = Net(cfg["d"], cfg["target"])
        n = sum(q.numel() for q in net.parameters())
        assert cfg["d"] == 256 or n <= 3_000_000, (arm, n)
        mv = hamleler(net.eval(), boards[:3], torch.device("cpu"))
        assert all(m in x.legal_moves for m, x in zip(mv, boards[:3]))
        print(f"{arm}: {n:,} parameters, moves legal", flush=True)
    print("SELF TEST PASSED", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--train", choices=sorted(ARMS))
    ap.add_argument("--butce", type=float, default=300.0, help="training seconds, compile excluded")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=0, help="stop after n steps (speed check)")
    ap.add_argument("--ckpt", default="rival.pt")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    if a.test:
        self_test()
    if a.train:
        train(a)
