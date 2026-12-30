# Saflık sözleşmesi

## Maçta (rekor iddiasının şartı)
1. Ağ konuma bir kez bakar; yasal hamleler arasından en yüksek puanlıyı oynar. Başka adım yok.
2. Arama, MCTS, tahtada hamle deneme, motor, açılış kitabı, oyun sonu tablosu, tekrar kontrolü, elle yazılmış süzgeç yok.
3. Girdi yalnız: taşların kareleri (sıradaki tarafın gözünden), rok hakları, geçerken alma sütunu. Kuralla hesaplanmış bilgi (şah mı, yasal hamle sayısı, materyal, tehdit haritası) yok.
4. Bir hamlenin puanı öteki yasal hamlelere bağlı olamaz (`saflik.py`, sınav 4).

## Kıyasta
5. Rakip 9M kendi yayınladığı ayarlarla oynar (`mac.py`: depodaki tekrar ayarı ve turnuva bitiş kuralları; hakem Stockfish yalnız oyunu bitirir). Bizde hiçbiri yok.
6. Hüküm, geliştirmede hiç bakılmamış açılış kümesinde verilir; kurallar maçtan önce yazılır; kod, ağırlık ve maç kayıtları açık olur.

## Eğitimde (beyan edilir)
Etiketler Lichess'in Stockfish değerlendirmeleridir (9M de Stockfish etiketiyle eğitildi). Motor yalnız eğitim verisinde ve maçta hakemdir; hamle seçmez.

## Açık nokta
Işın geçirgenliği: mimari iki kare arasında hangi karelerin olduğunu bilir, ne kadar kestiğini öğrenir. Taş hareket kuralı ya da arama değildir; 9M'de yoktur.

## Denetim
`python saflik.py mert_sonsuz` her yeni sürümde eğitimden önce koşulur; geçmeyen sürüm kullanılmaz.
