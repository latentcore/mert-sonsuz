# Mert∞

Aramasız, hamleyi tek bakışta seçen küçük bir satranç ağı. 2.979.516 parametre, tek laptop (RTX 4060 8 GB), 28 dakika eğitim.

## Ölçülen (30 Aralık 2026)

| Sınav | Sonuç |
|---|---|
| DeepMind 9M (yayınlanan ağırlık, kendi tekrar ayarıyla), 800 maç | %7,8 |
| Stockfish `UCI_Elo 2000` (100 ms), 200 maç | %76,5 → o cetvelde ≈2205 |
| Stockfish `UCI_Elo 2300`, 500 maç (bir önceki sürüm, 0.34) | %65 |
| Motorun en iyi hamlesiyle eşleşme (val) | 0,5155 |

Hedef 9M'yi kafa kafaya geçmek; **henüz çok uzağız** (kaba fark ≈440 Elo). Bu sayılar FIDE Elo'su değildir.

## Kurallar

`SAFLIK.md`: hamle seçiminde ağ tam bir kez çağrılır; arama, motor, elle hesaplanmış girdi yok. Her yeni sürümde `python saflik.py mert_sonsuz`.
Dürüstlük notları: ışın geçirgenliği (iki kare arasındaki kareler) mimarinin içinde ve 9M'de yok; eğitim etiketleri Lichess'in Stockfish değerlendirmeleri.

## Çalıştırma

1. `pip install -r requirements.txt`, bir de Stockfish (`STOCKFISH` ortam değişkeni).
2. Lichess değerlendirme dosyası (`lichess_db_eval.jsonl.zst`, database.lichess.org, CC0): `LICHESS_EVAL=<yol>`.
3. `python paketle.py` → `veri/` · sonra `python duzelt_paket.py --parca 11` → `veri_rok/` (rok hedeflerini düzeltir).
4. `python mert_sonsuz.py --egit --butce 1680 --lr 6e-3 --deger 0.2 --ag 0.4 --ac 0.2 --faz faz_hedef.json --ckpt mert.pt`
5. Maç: `MERT=mert_sonsuz ACILIS=200 python mac.py mert.pt deneme` (rakip 9M: ağırlığı DeepMind'ın `searchless_chess` deposundan, CC-BY 4.0; `rakip_9M/indirilen/` altına).

## Daha büyük ekran kartı hakkında

Rekor iddiası **tek laptop ve 30 dakika** koşuluyla kuruluyor. Daha güçlü kartta yapılan koşular deneme ve araştırma içindir; iddiaya karıştırılmaz.

© 2026 Mert Yünlü. Tüm hakları saklıdır (ayrıntı: `LICENSE`). Özel depo; herkese açık yapma kararı proje sahibinindir.
