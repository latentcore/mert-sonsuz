# Mert-sonsuz (Mert∞)

**Hamlesini tek bakışta seçen, 3 milyon parametreli, tek laptop ekran kartında 28 dakikada eğitilen satranç ağı.**
Maçta arama ve motor yok.

Hedef: DeepMind'ın yayınladığı 9M modelini bu bütçeyle kafa kafaya yenmek. **Henüz başaramadık.** 28 dakikalık
bütçeyle 800 maçta %7,8. Aynı laptopta on saat eğitilen, yine 9M'den küçük ve yine tek bakışlı büyük sürüm **%27,8** (fark kabaca 166 Elo).

## Uzun koşu (31 Aralık 2026, sürüm 0.66)

| Sınav | Sonuç |
|---|---|
| DeepMind 9M, kendi ayarlarıyla, 800 maç | **%27,8 ± 2,4** (94 G, 256 B, 450 M) |
| Aşağıdaki 28 dakikalık modelimiz, 1.200 maç | %74,3 |
| Stockfish `UCI_Elo 2000`, 200 maç | %91,0 (o cetvelde ≈2402) |

9M satırı düzeltilmiş rövanştır: maç kodu ağı eğitimdekinden farklı bir sayıyla çalıştırıyordu, o hâliyle ilk ölçüm %26,7 idi.
Sonraki iki satır hâlâ eski sayıyla ölçülmüştür; bu gece yeniden oynanır.

7.624.381 parametre, 9 saat 50 dakikada 108,9 milyon konum. Hamle hedefleri bir Leela ağından; etiketler aynı kartta ≈100 dakika daha sürdü.
Kurallar koşudan önce yazıldı ([RULES.md](RULES.md)); onlara göre yeni en iyi, **rekor değil**.

## 28 dakikalık bütçe (30 Aralık 2026, sürüm 0.38)

| Sınav | Sonuç |
|---|---|
| DeepMind 9M, kendi ayarlarıyla, 800 maç | **%7,81** (10 G, 105 B, 685 M) |
| Stockfish `UCI_Elo 2000`, 200 maç | **%76,5** (o cetvelde ≈2205; FIDE Elo'su değil) |
| Önceki en iyi modelimiz, 600 maç | %55,2 |
| DeepMind'ın 10.000 bulmacası (onların sayım kuralı) | **%73,89** (onların 9M'si: %86,20) |

Maçlar, geliştirme sırasında da kullanılan açılışlarla oynandı: ölçümdür, iddia değil. İddia, hiç görülmemiş
açılışlarla yapılır. Her sonucun nasıl yargılanacağı koşudan **önce** yazılır: [RULES.md](RULES.md).

Rakip, DeepMind'ın yayınladığı ağırlıkların bizim PyTorch kopyamızdır. Kendi bulmaca setlerinde %86,20 alıyor
(ortalama ağırlıklarla %86,38); makaleleri %88,9 diyor. Farkın nedenini bulamadık.

## Nasıl çalışıyor
- Her kare bir jeton; 8 dönüştürücü katmanı, genişlik 192, 6 kafa.
- Dikkat yanlılıkları: göreli kare farkı, konuma göre şablonlar (GAB), öğrenilen **ışın geçirgenliği** (her
  taşın bir çizgiyi ne kadar kestiği) ve taşa göre geometri.
- Nereden × nereye politika başlığı; değer ve kazanma-beraberlik-kayıp başlıkları.
- Yalnız eğitimde: 4 ve 8 yarım hamle sonraki tahta ve rakibin cevabı.

## Depo
| Yol | İçinde ne var |
|---|---|
| `run.py` | hepsi tek komutta |
| `mert_sonsuz.py` | model ve eğitim, tek dosya |
| `label_leela.py` | eğitim için hoca etiketleri (ayrı program, GPL-3.0-or-later) |
| `tahta.py` | tahtanın kodlanması ve hamle sözlüğü |
| `data.py`, `tools/` | eğitim verisi, bulmacalar, ölçümler |
| `mac.py` | maçlar |
| `rakip9m.py` | DeepMind'ın 9M'si |
| `rakip_dm.py` | DeepMind'ın yöntemleri, bizim bütçemizle eğitiliyor |
| `saflik.py`, [PURITY.md](PURITY.md) | saflık kuralları ve otomatik sınavı |
| `openings/`, `results/` | sayıların arkasındaki açılışlar ve maç kayıtları |

Kurulum komutları için [README.md](README.md).

© 2026 Mert Yünlü. Tüm hakları saklıdır ([LICENSE](LICENSE)).
