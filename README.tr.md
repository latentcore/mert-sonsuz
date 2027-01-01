# Mert-sonsuz (Mert∞)

**Hamlesini tek bakışta seçen, tek laptop ekran kartında sıfırdan eğitilen satranç ağı.** Maçta arama ve motor yok.

Hedef: DeepMind'ın yayınladığı 9M modelini, ondan küçük bir ağ ve çok daha az hesapla kafa kafaya yenmek. **Henüz başaramadık: en iyi model %33,7 alıyor.**

Sonuçlar 1 Ocak 2027 itibarıyladır.

| Sınıf | Ağ | Tek RTX 4060 Laptop'ta eğitim | DeepMind 9M'ye, 800 maç |
|---|---|---|---|
| 30 dakika | 2.999.009 parametre | 28 dakika, hamle hedefleri bir Leela ağından | **%11,9**, kabaca 348 Elo geride |
| Bir gece | 7.624.381 parametre (9M: 8.954.240) | 9 sa 50 dk, hamle hedefleri bir Leela ağından | %27,8, kabaca 166 Elo geride |
| İki koşu | aynı ağ, eğitimi sürdürüldü | toplam 18 sa 30 dk | **%33,7**, kabaca 118 Elo geride |

Hamle başına hesap (ölçüldü, `tools/compute.py`): 9M her yasal hamle için ağı ayrı çalıştırır (hamle başına 18,7 milyar çarpma-toplama);
bir gecelik model bunun **40'ta biriyle** (468 milyon), 30 dakikalık model **112'de biriyle** (167 milyon) oynar.

Küçük ve tek bakışlı bir ağla 9M'yi geçmek tek başına ilk olmazdı (6M'lik CF-6M kendi turnuvasında 9M'nin ≈100 Elo üstünde,
arXiv 2409.12272); bu projenin ölçtüğü şey bütçe: tek tüketici ekran kartı, 30 dakika ya da bir gece.

## 30 dakikalık sınıf (1 Ocak 2027, sürüm 0.68)

| Sınav | Sonuç |
|---|---|
| DeepMind 9M, kendi ayarlarıyla, 800 maç | **%11,9 ± 1,6** (17 G, 156 B, 627 M) |
| Önceki 28 dakikalık model 0.38, 1.200 maç | %56,9 (437 G, 492 B, 271 M) |
| Stockfish `UCI_Elo 2000`, 200 maç | %82,0 (141 G, 46 B, 13 M) |

Sıfırdan 1.680 saniye (10,6 milyon konum), ikinci koşunun verisi, hocası ve tarifiyle. Hoca etiketleri bu sürenin içinde değil, aynı kartta ≈145 dakika
sürdü. Sınıfının yeni en iyisi, **rekor değil**.

## Üçüncü aşama (1 Ocak 2027): iyileşme yok

İkinci koşunun modeli 4 saat 53 dakika daha eğitildi (55,0 milyon konum; üç aşama toplam 23 saat 23 dakika). 9M'ye 800 maçta **%31,4 ± 2,4**
(105 G, 292 B, 403 M), ikinci koşunun modeline 1.200 maçta %52,0. Kural 9M'ye %33,69'dan fazlasını istiyordu; en iyi model ikinci koşununki olarak kaldı.

## İkinci koşu (31 Aralık 2026, sürüm 0.67): en iyi model

| Sınav | Sonuç |
|---|---|
| DeepMind 9M, kendi ayarlarıyla, 800 maç | **%33,7 ± 2,4** (110 G, 319 B, 371 M) |
| Aşağıdaki ilk uzun koşu, 1.200 maç | %52,5 (353 G, 553 B, 294 M) |
| Stockfish `UCI_Elo 2000`, 200 maç | %94,2 (179 G, 19 B, 2 M) |

İlk koşunun ağırlığından 8 saat 39 dakika daha sürdü (95,3 milyon konum, havuzun 5 milyonu yeni); hocası Lichess verisindeki motor
çizgileriyle düzeltildi. Koşudan önce yazılan kurallara göre ([RULES.md](RULES.md)) yeni en iyi, **rekor değil**.

## Uzun koşu (31 Aralık 2026, sürüm 0.66)

| Sınav | Sonuç |
|---|---|
| DeepMind 9M, kendi ayarlarıyla, 800 maç | **%27,8 ± 2,4** (94 G, 256 B, 450 M) |
| Aşağıdaki 28 dakikalık modelimiz, 1.200 maç | %79,4 |
| Stockfish `UCI_Elo 2000`, 200 maç | %93,8 |

Satırlar düzeltilmiş rövanştır: maç kodu ağı eğitimdekinden farklı bir sayıyla çalıştırıyordu; o hâliyle ilk ölçümler %26,7, %74,3 ve %91,0 idi.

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
(ortalama ağırlıklarla %86,38); makaleleri %88,9 diyor. Başka bir makale de yayınlanan 9M'yi aynı bulmacalarda %86,2 ölçüyor (arXiv 2605.19091); fark büyük ihtimalle kopyamızda değil, yayınlanan ağırlıkta.

## Nasıl çalışıyor
- Her kare bir jeton; 8 dönüştürücü katmanı, genişlik 192, 6 kafa.
- Dikkat yanlılıkları: göreli kare farkı, konuma göre şablonlar (GAB), öğrenilen **ışın geçirgenliği** (her
  taşın bir çizgiyi ne kadar kestiği) ve taşa göre geometri.
- Nereden × nereye politika başlığı; değer ve kazanma-beraberlik-kayıp başlıkları.
- Yalnız eğitimde: 4 ve 8 yarım hamle sonraki tahta ve rakibin cevabı.
- Uzun koşu: genişlik 320, 10 kafa; hamle hedefi bir Leela ağının bütün hamle dağılımı; yumuşatılmış hedef için yalnız eğitimde ek baş.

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

© 2026 Mert Yünlü. [Apache License 2.0](LICENSE); yalnız `label_leela.py` [GPL-3.0-or-later](LICENSES/GPL-3.0.txt). Başkalarından uyarlanan parçalar [`NOTICE`](NOTICE) dosyasında.
