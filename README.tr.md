# Mert-sonsuz (Mert∞)

**Hamlesini tek bakışta seçen, 3 milyon parametreli, tek laptop ekran kartında 28 dakikada eğitilen satranç ağı.**
Maçta arama ve motor yok.

Hedef: DeepMind'ın yayınladığı 9M modelini bu bütçeyle kafa kafaya yenmek. **Henüz başaramadık:** 800 maçta
%7,8; fark kabaca 430 Elo.

| Sınav (30 Aralık 2026, sürüm 0.38) | Sonuç |
|---|---|
| DeepMind 9M, kendi ayarlarıyla, 800 maç | %7,81 (10 G, 105 B, 685 M) |
| Stockfish `UCI_Elo 2000`, 200 maç | %76,5 (o cetvelde ≈2205; FIDE Elo'su değil) |
| Önceki en iyi modelimiz, 600 maç | %55,2 |

Bu maçlar geliştirme sırasında da kullanılan açılışlarla oynandı: ölçümdür, iddia değil. İddia, hiç görülmemiş
açılışlarla yapılır. Rakip, DeepMind'ın yayınladığı ağırlıkların bizim PyTorch kopyamızdır.

Kurulum ve ayrıntı için [README.md](README.md) · kurallar için [PURITY.md](PURITY.md) ·
maç kayıtları [results/](results/).

© 2026 Mert Yünlü. Tüm hakları saklıdır ([LICENSE](LICENSE)).
