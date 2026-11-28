# Takım planı (teslim: 29 Kasım 17:00 CET)

## Durum
- Çalışan: Qiskit yüzey kodu simülasyonu, MWPM, ML decoder, 6 seviyeli web oyunu, eşik ve ML analizleri, sunum notebook'u.
- Testler: `python -m tests.test_qec`, `python -m qec.code`, `python -m qec.ml` (hepsi geçiyor).

## Puanlama (McGill)
Sunum %40 · Etki %30 · Yöntem %20 · Qiskit %10

## Görev önerisi
| Kim | İş |
|---|---|
| Atakan | **Sunum (en büyük puan):** 5 dakikalık anlatı + slaytlar. Akış: problem → oyunu canlı oyna → "Y tuzağı" → eşik grafiği → bulgu. Notebook'taki grafikleri kullan. |
| Emre | **Playtest + veri:** herkes 6 seviyeyi oynasın. Sonuçları (Bilim bölümündeki tablo) topla. "İnsan vs MWPM" tablosunu sunuma koy. Zor/kolay gelen seviyeleri not et. |
| Kadir | **Deploy + teslim:** ortak GitHub reposu, GitHub Pages veya Vercel'e `game/` klasörünü yayınla, teslim formunu doldur (repo + demo linki). README'yi kontrol et. |
| Biz (Claude ile) | Decoder iyileştirmesi (hook-aware devre seviyesi grafik → eşik ~%1), oyun cilası, gerekirse yeni seviye. |

## GitHub'a yükleme
```bash
git remote add origin https://github.com/<ortak-hesap>/syndrome-hunter.git
git push -u origin main   # (branch adı master ise: git branch -M main)
```
Commit'ler şu an geçici bir yazar adıyla atıldı, isterseniz `git config user.name/user.email` ayarlayıp devam edin.

## Demo
GitHub Pages: repo Settings → Pages → "Deploy from branch", klasör olarak `/game` seçilemiyorsa
`game/` içeriğini `docs/` olarak kopyalayın veya Vercel'de Root Directory = `game` yapın.
