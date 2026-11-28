# Takım planı (teslim: 29 Kasım 17:00 CET)

## Durum
- Çalışan: Qiskit yüzey kodu simülasyonu, MWPM, ML decoder, 8 seviye + Quantum Memory modlu web oyunu, eşik ve ML analizleri, sunum notebook'u.
- Yenilikler: ısı görüşü ipucu (kesin posterior olasılıklar), "Your Logical Error Curve" (oyuncunun kendi mantıksal hata eğrisi),
  devre seviyesi DEM decoder (eşik altında 3–9× daha az hata), IBM heavy-hex cihaz analizi (yanlış alarm 3.2% → 10.1%).
- Sunumda vurgulanacak 3 bulgu: (1) insan sadece Y hatalarında MWPM'i yenebilir, (2) doğru hata modeli decoder'ı 3–9× iyileştirir,
  (3) heavy-hex'e routing yanlış alarmları 3 katına çıkarır → qLDPC'nin pratik gerekçesi.
- Yeni: "What really happened?" paneli (en olası 3 hata zinciri + karar kalitesi + güven kalibrasyonu),
  Quantum Memory hayatta kalma modu (zamanlayıcı, backlog, kozmik ışınlar), kozmik ışın hata tabanı grafiği.
- Decoder Arena: Greedy (kendi yazdığımız) / MWPM / gürültüyü bilen MWPM / en iyi olası decoder. Yeni seviye: Hot Qubits.
- README'deki "Team and use of AI" bölümüne herkes kendi katkısını bir satırla yazsın (Personal Work kriteri).
- Testler: `python -m tests.test_qec`, `python -m qec.code`, `python -m qec.ml` (hepsi geçiyor).

## Puanlama (McGill)
Sunum %40 · Etki %30 · Yöntem %20 · Qiskit %10

## Görev önerisi
| Kim | İş |
|---|---|
| Atakan | **Sunum (en büyük puan):** 5 dakikalık anlatı + slaytlar. Akış: problem → oyunu canlı oyna → "Y tuzağı" → eşik grafiği → bulgu. Notebook'taki grafikleri kullan. |
| Emre | **Playtest + veri:** herkes 8 seviyeyi oynasın, özellikle son seviyeyi (Your Logical Error Curve, kendi mantıksal hata eğriniz) birkaç kez. Sonuçları (Bilim bölümündeki tablo) topla. "İnsan vs MWPM" tablosunu sunuma koy. Zor/kolay gelen seviyeleri not et. |
| Kadir | **Deploy + teslim:** ortak GitHub reposu, GitHub Pages veya Vercel'e `game/` klasörünü yayınla, teslim formunu doldur (repo + demo linki). README'yi kontrol et. |
| Biz (Claude ile) | Oyun cilası, sunum materyali, gerekirse gerçek IBM donanımında çalıştırma (token gerekir). |

## GitHub'a yükleme
```bash
git remote add origin https://github.com/<ortak-hesap>/syndrome-hunter.git
git push -u origin main   # (branch adı master ise: git branch -M main)
```
Commit'ler şu an geçici bir yazar adıyla atıldı, isterseniz `git config user.name/user.email` ayarlayıp devam edin.

## Demo
GitHub Pages: repo Settings → Pages → "Deploy from branch", klasör olarak `/game` seçilemiyorsa
`game/` içeriğini `docs/` olarak kopyalayın veya Vercel'de Root Directory = `game` yapın.
