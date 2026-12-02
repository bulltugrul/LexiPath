# LexiPath v2 — Multimodal Adaptive Language Tutoring System (`EN -> ES`)

**English-to-Spanish (`EN -> ES`)** uyarlamalı dil öğrenme ve veri madenciliği sistemi: **`100` İspanyolca kelime (`6` konu)**, **`4` modalite** (`Write`, `Listen`, `Speak`, `Visual`), **`500` gerçek Duolingo SLAM `es_en` öğrencisi** üzerinde sıfırdan eğitilmiş/çıkarılmış çok görevli ML & Veri Madenciliği çekirdeği ve yerel **`faster-whisper tiny` + `MFCC-DTW` + `359-D CV k-NN`** algı katmanı.

> Not: Eski v1 (`TR -> EN`, `LR12` + 48 kelime + `/pilot`) ara sınav sürümü yalnız `v1-midterm` git etiketinde korunur; bu çalışma ağacı LexiPath v2 (`EN -> ES`) sürümüdür.

---

## 1. Hızlı Kurulum ve Çalıştırma (Windows)

1. **`Kurulum.cmd`** (ilk seferde internet erişimiyle çalıştırın):
   - `.venv` (Python 3.13) ortamını oluşturur, `requirements-v2.txt` paketlerini kurar ve `src/setup_v2_offline.py --download-if-missing` ile `faster-whisper tiny` ağırlıklarını yerel önbelleğe indirip tüm V2 model dosyalarını doğrular.
2. **`Baslat.cmd`** (sonraki tüm çalıştırmalarda tamamen çevrimdışı):
   - Arka planda `http://127.0.0.1:8765` sunucusunu açar, V2 `/api/health` denetimini yapar ve tarayıcıyı başlatır.

### Doğrulama ve Testler
```powershell
node --check web/static/app.js
.\.venv\Scripts\python.exe -m unittest discover -s src -p "test_*.py" -v
.\.venv\Scripts\python.exe src\setup_v2_offline.py
.\.venv\Scripts\python.exe src\build_v2_submission.py --dry-run
```

---

## 2. Mimari ve Model Kökeni Özeti

- **Sıfırdan `slam_es_en_500` Üzerinde Eğitilenler:**
  - `HistGradientBoostingClassifier` (ceteris-paribus `monotonic_cst=-1` on `dt`, `DEV Log-Loss=0.4026`, blind `TEST Log-Loss=0.4060` vs `v1_lr12 0.4192`)
  - `Extended HLR` (hatırlama yarı ömrü $h$) + `MLP` + `RandomForest` (canlı **4 modelli komite anlaşmazlığı** $\sigma$, `24.7 ms`)
  - `HistGradientBoostingRegressor` (kaynak alıştırma süresi proxy'si / `Exercise RT Proxy`, `DEV ρ=0.411`)
  - `ElasticNet` (soğuk başlangıç İspanyolca kelime zorluğu, 785 kelime 5-fold CV `ρ=0.365`)
  - `K-Means (k=3)` + `GMM` + `PCA` + `Isolation Forest` (6D davranışsal profilleme) & `Apriori` (`566` eş-hata kuralı, blind `TEST` `1.189×` risk oranı)
- **Yerel Sinyal & Görsel İşleme (SLAM Dışı):** `359-D HSV+HOG+RGB+Hu` + Cosine k-NN görsel çeldirici seçici, `13-coeff MFCC-DTW` akustik benzerlik (`>= 0.30` akustik eşik).
- **İlgi Sohbeti (Onboarding, ekip yazımı veri):** `TF-IDF (kelime + karakter n-gram) + konu sözlüğü sayımları → One-vs-Rest LogisticRegression` çok etiketli ilgi sınıflandırıcı. Öğrencinin yazdığı her cevap 6 konu için olasılık üretir; olasılıklar noisy-OR ile ilgi profiline toplanır ve ≥ %40 olan konular önerilir. Veri: `data/v2/interest_utterances_en.json` (296 cümle) + ayrı `..._holdout.json` (60 cümle); ikisi de gerçek öğrenciden değil, ekip tarafından yazıldı. Metrikler: `outputs/v2_models/interest_model_v2.json` (5-fold CV micro-F1 0.889, holdout 0.904, sözlüksüz ablasyon 0.568, anahtar kelime baz çizgisi holdout 0.505). Yeniden eğitim: `python src/train_interest_model.py`.
- **Görsel İlgi Panosu (Onboarding):** 12 resim (her konudan 2). Seçim gözetimsiz: 359-D görüntü vektörlerinde konunun **medoidi** (en tipik resmi) + ona en uzak resim. Öğrencinin beğenileri ve resme bakma süreleri toplanır; süreler her öğrenci için ayrı kurulan **2 bileşenli Gaussian Mixture** (log süre) ile "göz attı / ilgilendi" diye kümelenir. Görsel profil, sohbet profiliyle noisy-OR ile birleştirilir (`src/visual_interest.py`). Beğenilen resimler "favori kelimeler" olarak kaydedilir.
- **Kelime × mod bilgisi:** Her kelime için Write, Listen, Speak ve Visual başarısı ayrı tutulur (son 4 cevap, Beta(1,1) düzeltmeli). Kelime seçiminde `mode_need = 0.35 × (en iyi diğer mod − bu mod) − 0.35 × (bu mod − en zayıf diğer mod)` faydaya eklenir: kelimenin zayıf olduğu modda öne çıkar, zaten iyi olduğu modda geri plana düşer. Simülasyon (her kelimenin bir zayıf modu, 4 tohum): tekrar sorularının kelimenin zayıf moduna denk gelme oranı %78 → %94. "Mastered" için artık Write ve Listen'da ayrı ayrı geçmek (her birinde son cevap doğru) gerekir; kelime haritasında eksik mod W/L harfiyle gösterilir.
- **Tek akışlı tanışma:** Sohbet 2 soru sorar (sadece yazı), son turda resimler sohbetin içinde açılır. Ardından "Şu konularla başlıyoruz" onay kartı çıkar: isim + önerilen konular → "Start with these topics". "Change topics" konu ekranını açar, "I'd rather choose topics myself" sohbeti atlayıp doğrudan konu seçtirir.
- **İlgiye Göre Kelime Seçimi:** Kelime fayda skoruna küçük bir ilgi bonusu eklenir: `0.20 × (konu ilgisi − seçili konuların ortalaması)`, panoda beğenilen resmin kelimesine `+0.15`, beğenilen resme görsel olarak en yakın 3 kelimeye (CV k-NN, aynı konu) `+0.05`. Tanılama testi en çok ilgilenilen konuyla başlar. Pratikte her 4 cevapta bir "Bu konunun kelimelerini seviyor musun?" sorulur; cevap ilgi profilini çevrimiçi günceller (`0.3` adımla). Simülasyonda favori konu payı ~%33'ten ~%45–59'a çıkar; geri kalan konular da çalışılmaya devam eder.
- **İlerleme ve Geri Bildirim:** (1) Kelime haritası: her kelime için *yeni / öğreniliyor / tekrar zamanı / öğrenildi* durumu, mevcut HGB + HLR tahmininden hesaplanır (öğrenildi = en az 2 doğru, son cevap doğru, hafıza yarı ömrü ≥ 7 gün; tekrar zamanı = tahmini hatırlama < %70 veya yarı ömür aşıldı). (2) 12 saatten uzun aradan sonra "tekrar hoş geldin" özeti ve tekrar zamanı gelen kelimeler. (3) Yanlış cevap başka bir katalog kelimesiyse ya da İngilizcesi yazıldıysa hedefli açıklama yapılır; karıştırılan kelime tekrar kuyruğuna girer. (4) Seçili bir konunun yarısı öğrenilince, ilgi profiline göre sıradaki konu önerilir (`POST /api/learners/<id>/topics`).
- **Dış Hazır Algı Omurgası:** `faster-whisper tiny` (telaffuz için `language="es"`, `local_files_only=True`).

---

## 3. Ana Belgeler ve Çıktılar

- [docs/requirements_v2.md](docs/requirements_v2.md) — Gereksinimler ve RTM izlenebilirlik matrisi (`FR-01..12`, `NFR-01..06`, `MLR-01..12`)
- [docs/kademe_1_final_report.md](docs/kademe_1_final_report.md) — Kademe 1 ve 7+7 algoritma benchmark + blind `TEST` raporu
- [docs/kademe_2_report.md](docs/kademe_2_report.md) — Kademe 2 çok görevli regresyonlar, Apriori kuralları ve 3 parçalı köken raporu
- [docs/hoca_gereksinim_takibi.md](docs/hoca_gereksinim_takibi.md) — Hocanın 30 maddelik isterleri + ara sınav sonrası geri bildirimlerinin güncel V2 karşılık ve kalan işler tablosu
- `outputs/v2_diagrams/01..06_*.{svg,png}` — 6 adet mimari ve ML diyagramı
- `src/build_v2_submission.py` — V2 temiz teslim arşivi (`output/submission/LexiPath_v2_Final.zip`) oluşturucu
