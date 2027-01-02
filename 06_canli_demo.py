"""
06_canli_demo.py — Bilgisayar kamerasıyla canlı bakış yönü tahmini
FET312 · ChurnGuard

Çalıştırma (GözPusulsa klasöründe, PowerShell):
    pip install mediapipe opencv-python
    python 06_canli_demo.py              # varsayılan: Model B3 (en iyi model)
    python 06_canli_demo.py --model A    # Model A (sıfırdan CNN)

Tuşlar:  q = çık · m = model değiştir (A / B3) · a = ayna görüntüsü aç/kapa · s = gözleri değiştir (oklar ters görünürse)

NASIL ÇALIŞIR — modelin eğitildiği MPIIGaze "Normalized" verisini birebir taklit eder:
  1. MediaPipe ile yüzdeki 6 nokta bulunur (4 göz köşesi + 2 ağız köşesi).
  2. MPIIGaze'in 6 noktalı 3B yüz modeli + solvePnP → kafa pozu (dönme) ve gözlerin 3B konumu.
  3. Her göz için Zhang vd. / Sugano vd. normalizasyonu: sanal kamera gözün tam karşısına, 600 mm uzağa
     alınır (odak 960) → 36×60 gri göz görüntüsü + histogram eşitleme. Kafa pozu da aynı dönüşümle döndürülür.
  4. Sağ göz (kişinin sağ gözü) eğitimde olduğu gibi aynalanır.
  5. Model normalize uzayda bakış vektörü verir → kamera uzayına geri döndürülür → ekrana ok çizilir.

SINIRLILIK: Kameranın iç parametreleri bilinmediği için yaklaşık değer kullanılır (odak ≈ görüntü genişliği).
Bu, kafa pozunu ve normalizasyonu biraz bozar; canlı doğruluk testteki 5,5°'den düşük olacaktır.
"""
import argparse, json, os, time, urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

KLASOR = Path(__file__).resolve().parent
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")

# MPIIGaze "6 points-based face model.mat" (mm). Sütunlar, görüntüde soldan sağa:
# kişinin sağ gözü dış köşe, sağ göz iç köşe, sol göz iç köşe, sol göz dış köşe, sağ ağız köşesi, sol ağız köşesi
YUZ_MODELI = np.array([
    [-45.096768, -21.312858, 21.312858, 45.096768, -26.299577, 26.299577],
    [-0.483773, 0.483773, 0.483773, -0.483773, 68.595035, 68.595035],
    [2.397030, -2.397030, -2.397030, 2.397030, 0.0, 0.0]], dtype=np.float64)
# Aynı 6 noktanın MediaPipe Face Mesh indeksleri (aynı sırayla)
MP_INDEKS = [33, 133, 362, 263, 61, 291]

ODAK_NORM, MESAFE_NORM, ROI = 960.0, 600.0, (60, 36)   # MPIIGaze normalize kamera ayarları (genişlik, yükseklik)


# ============================================================ modeller (03 ve 04 not defterleriyle aynı)
class GozCNN(nn.Module):
    def __init__(self, kanallar=(64, 128, 256), bn=True, dropout=0.3, oznitelik=256, gizli=128):
        super().__init__()
        katmanlar, giris = [], 1
        for c in kanallar:
            katmanlar += [nn.Conv2d(giris, c, 3, padding=1, bias=not bn),
                          nn.BatchNorm2d(c) if bn else nn.Identity(), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            giris = c
        self.govde = nn.Sequential(*katmanlar)
        self.oznitelik = nn.Sequential(nn.Flatten(), nn.Linear(kanallar[-1] * 4 * 7, oznitelik), nn.ReLU(inplace=True))
        self.bas = nn.Sequential(nn.Linear(oznitelik + 2, gizli), nn.ReLU(inplace=True),
                                 nn.Dropout(dropout), nn.Linear(gizli, 3))

    def forward(self, x, kafa):
        return F.normalize(self.bas(torch.cat([self.oznitelik(self.govde(x)), kafa], dim=1)), dim=1)


class ResNetBakis(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=None)
        self.omurga = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.bas = nn.Sequential(nn.Linear(512 + 2, 128), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(128, 3))

    def forward(self, x, kafa):
        return F.normalize(self.bas(torch.cat([self.havuz(self.omurga(x)).flatten(1), kafa], dim=1)), dim=1)


class Tahminci:
    """Normalize edilmiş göz görüntüsü (36×60 uint8) + 2B kafa açısı → normalize uzayda 3B bakış vektörü."""

    def __init__(self, ad, klasor=KLASOR, cihaz=None, kisisel=None):
        """kisisel: None = kişisel ince ayarlı model varsa onu kullan · False = her zaman orijinal B3"""
        self.ad = ad
        self.cihaz = cihaz or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with open(klasor / "islenmis" / "istatistikler.json", encoding="utf-8") as f:
            ist = json.load(f)
        self.mu, self.sd = ist["piksel_ortalama"], ist["piksel_std"]
        self.kafa_ort = torch.tensor(ist["kafa_ortalama"], dtype=torch.float32, device=self.cihaz)
        self.kafa_std = torch.tensor(ist["kafa_std"], dtype=torch.float32, device=self.cihaz)
        self.in_ort = torch.tensor(ist["imagenet_ortalama"], device=self.cihaz).view(1, 3, 1, 1)
        self.in_std = torch.tensor(ist["imagenet_std"], device=self.cihaz).view(1, 3, 1, 1)
        if ad == "A":
            self.model, dosya = GozCNN(), "modelA_tohum0.pt"
        else:
            self.model, dosya = ResNetBakis(), "modelB_B3_tohum0.pt"
            # 10_ince_ayar.py ile kişisel veriye ince ayar yapılmışsa o kullanılır (KISISEL_KAPALI=1 ile kapatılır)
            if (kisisel is not False and (klasor / "modeller" / "modelB_B3_kisisel.pt").exists()
                    and not os.environ.get("KISISEL_KAPALI")):
                dosya = "modelB_B3_kisisel.pt"
        self.kisisel = dosya.endswith("kisisel.pt")
        print(f"Model {ad}: modeller/{dosya}" + (" (kişisel ince ayarlı)" if self.kisisel else ""))
        yol = klasor / "modeller" / dosya
        if not yol.exists():
            raise FileNotFoundError(f"{yol} bulunamadı. Önce 03/04 not defterlerini çalıştırın.")
        self.model.load_state_dict(torch.load(yol, map_location=self.cihaz))
        self.model.to(self.cihaz).eval()

    def _hazirla(self, gozler_uint8):
        x = torch.from_numpy(np.ascontiguousarray(gozler_uint8)).to(self.cihaz).float().unsqueeze(1) / 255.0
        if self.ad == "A":
            return (x - self.mu) / self.sd
        x = F.interpolate(x, size=(144, 240), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        return (x - self.in_ort) / self.in_std

    @torch.no_grad()
    def __call__(self, gozler_uint8, kafa2d):
        """gozler_uint8: (N,36,60) uint8 · kafa2d: (N,2) radyan [pitch, yaw] → (N,3) birim vektör (numpy)."""
        k = (torch.from_numpy(np.asarray(kafa2d, dtype=np.float32)).to(self.cihaz) - self.kafa_ort) / self.kafa_std
        return self.model(self._hazirla(gozler_uint8), k).float().cpu().numpy()

    @torch.no_grad()
    def oznitelik(self, gozler_uint8):
        """Regresyon başından önceki görüntü öznitelikleri (A: 256, B3: 512 boyut / göz).
        08_goz_klavye.py'de kişiye özel kalibrasyon için kullanılır."""
        x = self._hazirla(gozler_uint8)
        if self.ad == "A":
            f = self.model.oznitelik(self.model.govde(x))
        else:
            f = self.model.havuz(self.model.omurga(x)).flatten(1)
        return f.float().cpu().numpy()


# ============================================================ geometri
def kafa_pozu(noktalar2d, kamera):
    """6 yüz noktasından kafa dönmesi (3×3) ve konumu (mm). MPIIGaze'deki gibi önce EPnP, sonra iyileştirme."""
    model = YUZ_MODELI.T.reshape(-1, 1, 3)
    pts = noktalar2d.reshape(-1, 1, 2).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(model, pts, kamera, None, flags=cv2.SOLVEPNP_EPNP)
    ok, rvec, tvec = cv2.solvePnP(model, pts, kamera, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    return cv2.Rodrigues(rvec)[0], tvec.reshape(3)


def goz_normalize(gri, hR, merkez, kamera):
    """Zhang vd. (2018) / Sugano vd. (2014) normalizasyonu.
    Döndürür: 36×60 göz, normalize kafa dönmesi (R·hR), M = S·R (veri setindeki bakış etiketleri M ile döndürülmüştür;
    bu, Original verisindeki 1.990 örnekle 0° farkla doğrulandı)."""
    mesafe = np.linalg.norm(merkez)
    kamera_norm = np.array([[ODAK_NORM, 0, ROI[0] / 2], [0, ODAK_NORM, ROI[1] / 2], [0, 0, 1]])
    S = np.diag([1.0, 1.0, MESAFE_NORM / mesafe])
    ileri = merkez / mesafe
    asagi = np.cross(ileri, hR[:, 0]); asagi /= np.linalg.norm(asagi)
    sag = np.cross(asagi, ileri); sag /= np.linalg.norm(sag)
    R = np.stack([sag, asagi, ileri])                     # satırlar: normalize kameranın eksenleri
    W = kamera_norm @ S @ R @ np.linalg.inv(kamera)
    goz = cv2.equalizeHist(cv2.warpPerspective(gri, W, ROI))
    return goz, R @ hR, S @ R


def kafa_2d(hR_norm):
    """MPIIGaze ReadMe formülü: Zv = M'nin 3. sütunu, pitch = asin(Zv[1]), yaw = atan2(Zv[0], Zv[2])."""
    zv = hR_norm[:, 2]
    return np.array([np.arcsin(np.clip(zv[1], -1, 1)), np.arctan2(zv[0], zv[2])])


def bakis_aci(g):
    """3B bakış vektörü → (pitch, yaw) derece (MPIIGaze ReadMe formülü)."""
    return np.degrees(np.arcsin(np.clip(-g[1], -1, 1))), np.degrees(np.arctan2(-g[0], -g[2]))


# ============================================================ yüz noktaları (MediaPipe Tasks)
def landmarker_kur():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    yol = KLASOR / "modeller" / "face_landmarker.task"
    if not yol.exists():
        print("MediaPipe yüz modeli indiriliyor (~4 MB)...")
        yol.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(LANDMARKER_URL, yol)
    secenek = vision.FaceLandmarkerOptions(
        # Yol yerine dosyanın içeriği veriliyor: MediaPipe, yolunda Türkçe karakter (Ö, ü, ı...) olan dosyayı açamıyor
        base_options=mp_python.BaseOptions(model_asset_buffer=yol.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_faces=1)
    lm = vision.FaceLandmarker.create_from_options(secenek)

    def bul(bgr, zaman_ms):
        sonuc = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                             data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), zaman_ms)
        if not sonuc.face_landmarks:
            bul.son_tum = None
            return None
        h, w = bgr.shape[:2]
        tum = np.array([[p.x * w, p.y * h] for p in sonuc.face_landmarks[0]])
        bul.son_tum = tum                                  # tüm yüz noktaları (göz kırpma algılama için)
        return tum[MP_INDEKS]
    bul.son_tum = None
    return bul


# ============================================================ bir kare
def kare_isle(bgr, noktalar, kamera, tahminci, gozleri_degistir=False):
    """Döndürür: her göz için (2B merkez, 3B merkez, kamera uzayında bakış), normalize göz görüntüleri."""
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hR, t = kafa_pozu(noktalar, kamera)
    yuz3d = hR @ YUZ_MODELI + t.reshape(3, 1)              # (3,6) kamera uzayında, mm
    gozler, kafalar, Rler, bilgiler = [], [], [], []
    # sütun 0–1: görüntüde soldaki göz = kişinin SAĞ gözü (MPIIGaze'de "right" → eğitimde aynalandı)
    for sutunlar, sag_goz in [((0, 1), True), ((2, 3), False)]:
        if gozleri_degistir:
            sag_goz = not sag_goz
        merkez3d = yuz3d[:, list(sutunlar)].mean(axis=1)
        goz, hR_n, M = goz_normalize(gri, hR, merkez3d, kamera)
        k2 = kafa_2d(hR_n)
        if sag_goz:                                          # eğitimdeki gibi: görüntü + yaw aynalanır
            goz, k2 = goz[:, ::-1], k2 * np.array([1, -1])
        gozler.append(goz); kafalar.append(k2); Rler.append(M)
        bilgiler.append((noktalar[list(sutunlar)].mean(axis=0), merkez3d, sag_goz))
    kare_isle.son = (np.stack(gozler), np.stack(kafalar), np.stack(Rler), [b[2] for b in bilgiler])
    g_norm = tahminci(np.stack(gozler), np.stack(kafalar))
    sonuc = []
    for g, M, (m2d, m3d, sag_goz) in zip(g_norm, Rler, bilgiler):
        if sag_goz:
            g = g * np.array([-1, 1, 1])                     # aynalamayı geri al
        g_kam = np.linalg.solve(M, g)                        # normalize uzaydan kamera uzayına (M⁻¹·g)
        sonuc.append((m2d, m3d, g_kam / np.linalg.norm(g_kam)))
    return sonuc, gozler


def toplu_bakis(tahminci, kareler, yigin=64):
    """Kaydedilmiş karelerden (kare_isle.son listesi) bir modelle bakış açıları ve öznitelikler.
    Döndürür: bakış (N,2) derece [pitch, yaw] · öznitelik (N, 2·d). 08 klavyede model seçimi için."""
    gozler = np.concatenate([k[0] for k in kareler])            # (2N,36,60)
    kafalar = np.concatenate([k[1] for k in kareler])
    g, f = [], []
    for i in range(0, len(gozler), yigin):
        g.append(tahminci(gozler[i:i + yigin], kafalar[i:i + yigin]))
        f.append(tahminci.oznitelik(gozler[i:i + yigin]))
    g, f = np.concatenate(g).reshape(len(kareler), 2, 3), np.concatenate(f).reshape(len(kareler), -1)
    bakis = []
    for (_, _, Mler, saglar), gg in zip(kareler, g):
        ort = np.zeros(3)
        for gi, M, sag in zip(gg, Mler, saglar):
            if sag:
                gi = gi * np.array([-1, 1, 1])
            gk = np.linalg.solve(M, gi); ort += gk / np.linalg.norm(gk)
        bakis.append(bakis_aci(ort / np.linalg.norm(ort)))
    return np.array(bakis), f


def ok_ciz(goruntu, bas3d, yon, kamera, uzunluk, renk, kalinlik):
    uclar, _ = cv2.projectPoints(np.stack([bas3d, bas3d + yon * uzunluk]).reshape(-1, 1, 3),
                                 np.zeros(3), np.zeros(3), kamera, None)
    a, b = uclar.reshape(-1, 2).astype(int)
    cv2.arrowedLine(goruntu, tuple(a), tuple(b), renk, kalinlik, tipLength=0.2)


# ============================================================ ana döngü

def kamera_ac(no=0, genislik=1280, yukseklik=720):
    """Kamerayı sağlam biçimde açar: önce istenen numara, sonra 0-3; Windows'ta DSHOW, MSMF ve varsayılan arka uç.
    Döndürür: (kap, ilk_kare) ya da (None, None)."""
    arkalar = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for i in [no] + [k for k in range(4) if k != no]:
        for a in arkalar:
            kap = cv2.VideoCapture(i, a)
            if not kap.isOpened():
                kap.release(); continue
            kap.set(cv2.CAP_PROP_FRAME_WIDTH, genislik); kap.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
            for _ in range(15):                       # bazı kameralar ilk kareleri boş verir
                ok, kare = kap.read()
                if ok and kare is not None:
                    print(f"Kamera açıldı (numara {i})")
                    return kap, kare
                time.sleep(0.1)
            kap.release()
    return None, None

def main():
    ap = argparse.ArgumentParser(description="Canlı bakış yönü tahmini")
    ap.add_argument("--model", choices=["A", "B3"], default="B3")
    ap.add_argument("--kamera", type=int, default=0, help="kamera numarası (0 = dahili kamera)")
    arg = ap.parse_args()

    tahminciler = {arg.model: Tahminci(arg.model)}
    aktif = arg.model
    print(f"Model {aktif} yüklendi · cihaz: {tahminciler[aktif].cihaz}")
    bul = landmarker_kur()

    # Windows'ta DirectShow daha hızlı açılır; Mac/Linux'ta varsayılan arka uç kullanılır
    kap, _ = kamera_ac(arg.kamera)
    if kap is None:
        raise SystemExit("Kamera açılamadı. Başka bir uygulama kamerayı kullanıyor olabilir.")
    ok, kare = kap.read()
    if not ok or kare is None:
        raise SystemExit("Kameradan görüntü alınamadı. --kamera 1 ile başka bir kamera deneyin.")
    h, w = kare.shape[:2]
    kamera = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)   # yaklaşık iç parametreler

    ayna, degistir, onceki, t0, fps, son_ms, t_onceki = True, False, None, time.time(), 0.0, -1, time.time()
    print("Tuşlar: q çık · m model değiştir · a ayna · s gözleri değiştir")
    while True:
        ok, kare = kap.read()
        if not ok:
            break
        zaman_ms = max(int((time.time() - t0) * 1000), son_ms + 1)   # MediaPipe artan zaman damgası ister
        son_ms = zaman_ms
        noktalar = bul(kare, zaman_ms)
        ciz = kare.copy()
        if noktalar is not None:
            sonuc, gozler = kare_isle(kare, noktalar, kamera, tahminciler[aktif], degistir)
            g_ort = np.mean([g for _, _, g in sonuc], axis=0)
            g_ort /= np.linalg.norm(g_ort)
            onceki = g_ort if onceki is None else 0.6 * onceki + 0.4 * g_ort   # titremeyi azalt
            onceki /= np.linalg.norm(onceki)
            for m2d, m3d, g in sonuc:
                ok_ciz(ciz, m3d, g, kamera, 60, (0, 200, 255), 2)             # her gözün kendi oku
            orta3d = np.mean([m3d for _, m3d, _ in sonuc], axis=0)
            ok_ciz(ciz, orta3d, onceki, kamera, 180, (60, 220, 60), 4)        # iki gözün ortalaması
            for x, y in noktalar.astype(int):
                cv2.circle(ciz, (x, y), 2, (255, 255, 0), -1)
            pitch, yaw = bakis_aci(onceki)
        if ayna:
            ciz = cv2.flip(ciz, 1)
        if noktalar is not None:
            # normalize göz görüntüleri (modelin gördüğü) sol üstte
            for i, goz in enumerate(gozler):
                buyuk = cv2.resize(goz, (180, 108), interpolation=cv2.INTER_NEAREST)
                ciz[10:118, 10 + i * 190:190 + i * 190] = cv2.cvtColor(buyuk, cv2.COLOR_GRAY2BGR)
            cv2.putText(ciz, f"pitch {pitch:+5.1f}  yaw {yaw:+5.1f} deg", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 220, 60), 2)
        else:
            cv2.putText(ciz, "Yuz bulunamadi", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        t1 = time.time(); fps = 0.9 * fps + 0.1 / max(t1 - t_onceki, 1e-3); t_onceki = t1
        cv2.putText(ciz, f"Model {aktif} | {fps:4.1f} FPS | q:cik m:model a:ayna s:gozler", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("FET312 ChurnGuard - Canli Bakis Tahmini", ciz)

        tus = cv2.waitKey(1) & 0xFF
        if tus == ord("q"):
            break
        if tus == ord("a"):
            ayna = not ayna
        if tus == ord("s"):
            degistir = not degistir
            print("Gözler", "değiştirildi" if degistir else "normal")
        if tus == ord("m"):
            aktif = "A" if aktif == "B3" else "B3"
            if aktif not in tahminciler:
                tahminciler[aktif] = Tahminci(aktif)
            print("Model:", aktif)
    kap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
