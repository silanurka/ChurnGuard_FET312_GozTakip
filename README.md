# Göz Takibi: MPIIGaze ile 3B Bakış Yönü Tahmini
**FET312 Derin Öğrenme · Final Projesi · Grup ChurnGuard**

| Ekip üyesi | Öğrenci no | Sorumluluk |
|---|---|---|
| Özlem Karakuş | 24040101037 | Veri hattı, Baseline, Model A (sıfırdan CNN), açısal kayıp |
| Sılanur Kaya | 24040101012 | Model B (ResNet-18 aktarım öğrenmesi), 3 tohumlu deneyler, hata analizi, sunum videosu |

## Proje çıktıları
| Çıktı | Dosya / bağlantı |
|---|---|
| Proje raporu | `FET312_Final_Raporu_ChurnGuard.docx` |
| PowerPoint sunumu | `ChurnGuard_FET312_Sunum.pptx` |
| Sunum videosu (YouTube) | eklenecek |
| Sunum videosu (MP4) | eklenecek |
| Veri seti | MPIIGaze, Kaggle kopyası: https://www.kaggle.com/datasets/dhruv413/mpiigaze (lisans gereği depoya kopyalanmadı) |
| Kişisel veri | 22 katılımcının yüz/göz görüntüleri gizlilik nedeniyle paylaşılmıyor; yalnızca eğitilmiş model (`modeller/modelB_B3_kisisel.pt`) depoda |

**Araştırma sorusu:** ImageNet üzerinde ön eğitilmiş bir ResNet-18, sıfırdan eğitilen çok girişli bir CNN'e kıyasla göz görüntülerinden 3B bakış yönünü daha düşük açısal hatayla tahmin edebilir mi?

**Görev:** Regresyon. Girdi: 36×60 gri göz görüntüsü + 2B kafa açısı (pitch, yaw). Çıktı: 3B birim bakış vektörü (gx, gy, gz).

---

## Sonuçlar
Test kümesi: daha önce hiç görülmemiş 2 kişi (p13, p14), 5.996 göz görüntüsü. Tüm değerler derece (°), 3 tohumun (0, 1, 2) ortalaması ± standart sapması.

| Model | Eğitilebilir param. | Doğrulama açısal hata | **Test açısal hata** | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| Baseline · ortalama tahminci | 0 | 8,53 | 9,88 | 6,34 | 7,78 |
| Baseline · Ridge regresyon | 6.489 | 6,84 | 7,20 | 4,60 | 5,85 |
| A · sıfırdan CNN | 2.238.915 | **5,15 ± 0,04** | 6,22 ± 0,11 | 3,96 ± 0,07 | 5,05 ± 0,09 |
| B1 · öznitelik çıkarma (omurga donuk) | 66.307 | 7,22 ± 0,05 | 7,27 ± 0,19 | 4,58 ± 0,12 | 5,99 ± 0,16 |
| B2 · kısmi ince ayar (layer4) | 8.460.035 | 5,34 ± 0,11 | 5,63 ± 0,03 | 3,56 ± 0,02 | 4,55 ± 0,03 |
| B3 · tam ince ayar | 11.242.819 | 5,25 ± 0,04 | **5,55 ± 0,07** | **3,52 ± 0,04** | **4,47 ± 0,07** |

**Kısaca:**
- **Aktarım öğrenmesi yalnızca ince ayarla işe yaradı.** Donuk ImageNet öznitelikleri (B1) Ridge seviyesinde kaldı. B2 ve B3 ise testte A'dan 0,6–0,7° daha düşük hata verdi. Öneride belirlenen "≥ 0,5° iyileşme" ölçütü sağlandı.
- **Doğrulamada A, testte B3 önde.** Doğrulama ve test kümelerinin her biri yalnızca 2 kişiden oluştuğu için kişiler arası fark sonuçları belirgin şekilde etkiliyor. B3'ün üstünlüğü büyük ölçüde p13'ten geliyor.
- **B3 bulanık görüntülere daha dayanıklı.** En bulanık %10'luk dilimde A'nın hatası 7,4°, B3'ün hatası 6,2°.

Grafikler `sekiller/` klasöründe: öğrenme eğrileri (`03_*`, `04_*`, `05_ogrenme_egrileri_karsilastirma.png`), tahmin–gerçek karşılaştırması (`05_tahmin_gercek.png`), en büyük hatalar (`05_en_buyuk_hatalar_*.png`), koşullara göre hata (`05_hata_kosullari.png`).

---

## Klasör yapısı
```
├── 01_veri_hazirlama.ipynb   .mat okuma, sağ göz aynalama, kişi bazlı bölme, normalizasyon istatistikleri
├── 02_baseline.ipynb         ortalama tahminci + Ridge regresyon (alpha araması)
├── 03_modelA.ipynb           sıfırdan CNN: A1→A4 varyantları, 12 denemelik rastgele arama, 3 tohum
├── 04_modelB.ipynb           ResNet-18: B1 / B2 / B3 senaryoları, 3 tohum
├── 05_sonuclar.ipynb         karşılaştırma tablosu + hata analizi (yeniden eğitim yapmaz)
├── 06_canli_demo.py          bilgisayar kamerasıyla canlı bakış tahmini (yerel çalıştırma)
├── 07_bakis_kontrol.py       kamera + bakış okuma ve kalibrasyonlu kumanda (08 klavye kullanır)
├── 08_goz_klavye.py          gözle yazı yazma: bakışla kutu seç, gözü 0,5 sn kapalı tutarak "bas"
├── KLAVYE_BASLAT.bat         Windows: çift tıkla → gözle klavyeyi açar
├── 09_veri_topla.py         kişisel veri: ekrandaki noktaya bakarken etiketli göz görüntüsü kaydı
├── 10_ince_ayar.py          B3 modeline kişisel veriyle ince ayar (önce/sonra ölçümüyle)
├── VERI_TOPLA.bat / INCE_AYAR.bat   Windows: çift tıkla → 09 / 10
├── CANLI_DEMO_BASLAT.bat     Windows: çift tıkla → canlı demoyu açar
├── ortak.py                  veri yükleme, metrikler (açısal hata, MAE, RMSE), tohum sabitleme
├── egitim.py                 ortak eğitim döngüsü, açısal kayıp, erken durdurma, AMP
├── requirements.txt
├── sonuclar/                 tüm ölçümler (.json) ve test tahminleri (.npz)
└── sekiller/                 rapordaki tüm grafikler
```
İşlenmiş verinin kendisi (`islenmis/mpiigaze_islenmis.npz`, 82 MB) veri lisansı nedeniyle, ağırlıkların çoğu (`modeller/`, ~430 MB) boyutları nedeniyle depoya eklenmedi; not defterleri çalıştırılınca yeniden oluşurlar. Canlı demo ve gözle klavyenin **yeniden eğitim yapmadan** çalışabilmesi için gereken dosyalar depodadır: `modeller/modelB_B3_tohum0.pt`, `modeller/modelA_tohum0.pt`, `modeller/face_landmarker.task`, `modeller/modelB_B3_kisisel.pt` (kişisel ince ayarlı model) ve `islenmis/istatistikler.json` (normalizasyon değerleri).

---

## Çalıştırma

Not defterleri **sırayla** çalıştırılmalı: `01 → 02 → 03 → 04 → 05`. 01, işlenmiş veriyi `islenmis/` klasörüne yazar, diğerleri bu klasörü okur.

### A) Google Colab
1. MPIIGaze'i [Kaggle](https://www.kaggle.com/datasets/dhruv413/mpiigaze)'dan indirip açın. İçinde `Data/Normalized` bulunan `MPIIGaze` klasörünü Google Drive'ınızda `MyDrive/MPIIGaze` konumuna yükleyin.
2. Yeni bir Colab not defterinde depoyu Drive'a klonlayın:
   ```python
   from google.colab import drive; drive.mount("/content/drive")
   %cd /content/drive/MyDrive
   !git clone https://github.com/ozlemkarakus/ChurnGuard_FET312_GozTakip.git
   ```
3. Drive'dan `ChurnGuard_FET312_GozTakip/01_veri_hazirlama.ipynb` dosyasını Colab ile açın. *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU* seçin ve **Tümünü çalıştır** deyin. Her not defterinin ikinci hücresi Drive'ı bağlar ve doğru klasöre geçer. Sonra 02, 03, 04 ve 05 için aynısını yapın.

### B) Yerel bilgisayar
```bash
git clone https://github.com/ozlemkarakus/ChurnGuard_FET312_GozTakip.git
cd ChurnGuard_FET312_GozTakip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # GPU'nuza uygun CUDA sürümü
pip install -r requirements.txt
```
`01_veri_hazirlama.ipynb` içindeki `VERI_KLASORU` satırını MPIIGaze klasörünüzün yoluna ayarlayın, ya da `MPIIGAZE_YOLU` ortam değişkenini tanımlayın.

**Süreler (RTX 3050 Laptop, 4 GB):** 01 ≈ 10 sn · 02 ≈ 1 dk · 03 ≈ 15 dk · 04 ≈ 60 dk · 05 ≈ 1 dk.

### C) Canlı kamera demosu ve gözle klavye (Windows: çift tıklama)
Klasördeki **`KLAVYE_BASLAT.bat`** ya da **`CANLI_DEMO_BASLAT.bat`** dosyasına çift tıklayın. Eksik paketler (PyTorch, MediaPipe, OpenCV, pygame) ilk açılışta kendiliğinden kurulur; model ağırlıkları depoda hazır olduğu için yeniden eğitim gerekmez. GPU yoksa CPU'da çalışır.

Elle çalıştırmak için:
Eğitilmiş modellerle (01–04 çalıştırıldıktan sonra) bilgisayar kamerasından canlı bakış tahmini:
```bash
pip install mediapipe opencv-python
python 06_canli_demo.py            # Model B3 · --model A ile sıfırdan CNN
```
Tuşlar: `q` çıkış · `m` model değiştir (A / B3) · `a` ayna · `s` gözleri değiştir.

Akış: MediaPipe ile 6 yüz noktası (4 göz köşesi, 2 ağız köşesi) bulunur → MPIIGaze'in 6 noktalı 3B yüz modeli ve `solvePnP` ile kafa pozu hesaplanır → her göz, MPIIGaze ile aynı yöntemle normalize edilir (sanal kamera, 600 mm, odak 960, 36×60, histogram eşitleme) → model tahmini kamera uzayına geri döndürülüp ok olarak çizilir. Normalizasyon, MPIIGaze *Original* verisinde veri setinin kendi normalize görüntüleriyle karşılaştırıldı: görüntü korelasyonu 0,995–0,999, kafa açıları birebir aynı. Kameranın iç parametreleri bilinmediği için yaklaşık değer kullanılır (odak ≈ görüntü genişliği); bu nedenle canlı doğruluk, test sonuçlarından düşüktür.


**Gözle klavye:** `python 08_goz_klavye.py` (ya da `KLAVYE_BASLAT.bat`). Ekran büyük kutulara bölünür; bakışla bir kutu seçilip göz ~0,5 sn kapalı tutulunca kutu açılır, ikinci adımda harf seçilir (doğal göz kırpmaları yok sayılır; göz kapanma, MediaPipe göz noktalarından hesaplanan göz açıklık oranıyla algılanır). `+`/`-` kutu sayısını değiştirir (4, 6, 8, 9, 12); `t` **isabet testi** açar: rastgele bir kutu yanar, ona bakılıp seçilir ve her kutu sayısı için doğru seçim oranı ölçülür.

**Kişisel ince ayar:** MPIIGaze laptop kullanımı sırasında toplandığı için aşağı ve uçlara bakış örnekleri az (15°'den fazla aşağı ve 10°'den fazla sağ: verinin %1,8'i); model bu açıları içeri çeker. `09_veri_topla.py` ekranda 7×5 ızgarada (köşeler dahil) gezen noktaya bakarken iki gözün normalize görüntüsünü ve geometrik bakış etiketini kaydeder (biçim MPIIGaze ile aynı). `10_ince_ayar.py` B3'ü bu veriyle ince ayarlar: noktaya göre bölme (test noktaları eğitimde hiç görülmez), yığının yarısı MPIIGaze (unutmayı önlemek için), BatchNorm dondurulmuş, erken durdurma ayrı doğrulama noktalarıyla. Kişisel test, sağ alt bölge ve MPIIGaze testi için önce/sonra hata `sonuclar/kisisel_ince_ayar.json` ve `sekiller/10_kisisel_ince_ayar.png` dosyalarına yazılır. `modeller/modelB_B3_kisisel.pt` varsa 06/07/08 onu otomatik kullanır (`KISISEL_KAPALI=1` ile kapatılır).

### Yeniden üretilebilirlik
- Örnek seçimi: `seed = 42`. Model eğitimleri: `seed = 0, 1, 2`. Hiperparametre araması: `random.Random(2026)`. cuDNN deterministik modda.
- Aynı tohumla tekrarlanan eğitimler birebir aynı sonucu verdi (A1–A4 varyantları iki kez çalıştırıldı).
- Kaggle sürümünde resmî *Evaluation Subset* listesi bulunmadığından kişi başı 1.500 sol + 1.500 sağ göz sabit tohumla seçildi. p13'te yalnızca 1.498 görüntü bulunduğu için toplam 44.996 örnek.

---

## Ortak deney protokolü
| | |
|---|---|
| Bölme | Kişi bazlı: eğitim p00–p10 (33.000), doğrulama p11–p12 (6.000), test p13–p14 (5.996) |
| Kayıp | Açısal kayıp (°): çıktı birim küreye izdüşürülür, `acos(ĝ·g)` |
| Bütçe | En fazla 30 dönem, erken durdurma (sabır = 5), en iyi doğrulama ağırlıkları geri yüklenir |
| Seçim | Tüm model ve hiperparametre seçimleri yalnızca doğrulama kümesiyle |
| Test | En sonda bir kez, `model.eval()` + `torch.no_grad()` |
| Ön işleme | A: eğitim kümesi ortalaması/SS. B: 144×240'a büyütme, 3 kanal, ImageNet ortalaması/SS |

---

## Kaynaklar
[1] X. Zhang, Y. Sugano, M. Fritz, and A. Bulling, "Appearance-based gaze estimation in the wild," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2015, pp. 4511–4520.

[2] X. Zhang, Y. Sugano, M. Fritz, and A. Bulling, "MPIIGaze: Real-world dataset and deep appearance-based gaze estimation," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 41, no. 1, pp. 162–175, Jan. 2019.

[3] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.

[4] Y. Sugano, Y. Matsushita, and Y. Sato, "Learning-by-synthesis for appearance-based 3D gaze estimation," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2014, pp. 1821–1828.

[5] A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2019, pp. 8024–8035.

[6] TorchVision maintainers and contributors, "TorchVision: PyTorch's computer vision library," 2016. [Online]. Available: https://github.com/pytorch/vision

**Veri lisansı:** MPIIGaze, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) lisansı altındadır. Bu depo yalnızca akademik amaçlıdır ve aynı lisansla paylaşılmıştır.
