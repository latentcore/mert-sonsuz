# -*- coding: utf-8 -*-
"""Saflık sınavı (SAFLIK.md). python saflik.py [mert_sonsuz]
1) Kuralla hesaplanmış sütunlar değişince çıktı AYNEN kalıyor mu.
2) Maçta hamle seçimi ağı tam bir kez mi çağırıyor.
3) Seçim sırasında tahtada hamle oynatılıyor ya da motor açılıyor mu."""
import importlib
import os
import sys

sys.dont_write_bytecode = True
import chess
import chess.engine
import torch

M = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "mert_sonsuz")
sys.stdout.reconfigure(encoding="utf-8")
torch.manual_seed(0)
dev = torch.device("cpu")
model = M.MertSonsuz().eval()
with torch.no_grad():
    for p in model.parameters():                     # sıfırla başlayan parçalar da sınansın
        p.add_(torch.randn_like(p) * 0.02)

# 1 — yasak sütunlar
fenler = ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 5",
          "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1")
kalan = []
for fen in fenler:
    b = chess.Board(fen)
    p, m, ters = M.TB.encode_position(b)
    legal = torch.from_numpy(M.TB.legal_move_ids(b, flipped=ters).astype("int64"))[None]
    p, m = torch.from_numpy(p.astype("int64"))[None], torch.from_numpy(m.astype("int64"))[None]
    bozuk = m.clone()
    for i in (0, 6, 7, 8, 9, 10, 11):                # sıra, saatler, şah, yasal hamle sayısı, materyal
        bozuk[0, i] = (bozuk[0, i] + 1) % M.META_CARDINALITIES[i]
    with torch.no_grad():
        a, c = model(p, m, legal), model(p, bozuk, legal)
    kalan.append(max(float((x - y).abs().max()) for x, y in zip(a, c)))
print(f"1) yasak sütun etkisi (en büyük fark): {max(kalan):.2e}")
assert max(kalan) == 0.0, "KALDI: kuralla hesaplanmış bilgi ağa giriyor"

# 2 + 3 — tek geçiş, tahtada deneme yok, motor yok
say = [0]
model.register_forward_hook(lambda *a: say.__setitem__(0, say[0] + 1))


def yasak(*a, **k):
    raise AssertionError("KALDI: hamle seçerken tahtada hamle oynatıldı ya da motor açıldı")


b = chess.Board(fenler[0])
eski = chess.Board.push, chess.engine.SimpleEngine.popen_uci
chess.Board.push, chess.engine.SimpleEngine.popen_uci = yasak, yasak
try:
    m = M.hamle_sec(model, b, dev)
finally:
    chess.Board.push, chess.engine.SimpleEngine.popen_uci = eski
assert m in b.legal_moves and say[0] == 1, f"KALDI: ağ {say[0]} kez çağrıldı"
print(f"2) ağ çağrısı: {say[0]} | 3) tahtada deneme ve motor: yok")

# 4 — bir hamlenin puanı öteki yasal hamlelere bağlı değil (yasal hamle listesi ağa bilgi olarak sızmıyor)
fark = 0.0
for fen in fenler:
    b = chess.Board(fen)
    p, m, ters = M.TB.encode_position(b)
    legal = torch.from_numpy(M.TB.legal_move_ids(b, flipped=ters).astype("int64"))[None]
    p, m = torch.from_numpy(p.astype("int64"))[None], torch.from_numpy(m.astype("int64"))[None]
    yari = legal[:, ::2]
    with torch.no_grad():
        tam, az = model(p, m, legal), model(p, m, yari)
    fark = max(fark, float((tam[0][:, ::2] - az[0]).abs().max()))
    if len(tam) > 3:
        fark = max(fark, float((tam[3][:, ::2] - az[3]).abs().max()))
print(f"4) öteki hamlelerin etkisi (en büyük fark): {fark:.2e}")
assert fark < 1e-4, "KALDI: yasal hamle listesi bir hamlenin puanını değiştiriyor"
print("SAFLIK GEÇTİ (açık nokta: ışın geometrisi mimaride)")
