"""
07_bakis_kontrol.py — Kamera + bakış okuma (BakisKaynagi) ve kalibrasyonlu kumanda (Kumanda)
FET312 · ChurnGuard

08_goz_klavye.py bu modülü kullanır. Kamera karesinden 06_canli_demo.py'deki doğrulanmış hat ile
(MediaPipe yüz noktaları → solvePnP kafa pozu → göz normalizasyonu → model) bakış ve kafa açılarını okur;
Kumanda bu açıları kalibrasyonla [-1, 1] aralığında bir kontrol değerine çevirir (BAKIŞ ya da KAFA modu).
"""
import importlib, math, os, sys, time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

KLASOR = Path(__file__).resolve().parent
sys.path.insert(0, str(KLASOR))
demo = importlib.import_module("06_canli_demo")      # Tahminci, kare_isle, kafa_pozu, kafa_2d, bakis_aci, ...

class BakisKaynagi:
    """Her çağrıda kameradan bir kare okur. Döndürür: (kare_bgr, bakış (pitch, yaw)°, kafa (pitch, yaw)°) ya da Nones."""

    def __init__(self, model_ad, kamera_no=0):
        self.tahminciler = {model_ad: demo.Tahminci(model_ad)}
        self.aktif = model_ad
        self.bul = demo.landmarker_kur()
        self.kap = cv2.VideoCapture(kamera_no, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(kamera_no)
        self.kap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); self.kap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ok, kare = self.kap.read()
        if not ok or kare is None:
            raise SystemExit("Kamera açılamadı. Başka bir uygulama kullanıyor olabilir (06 demoyu kapatın).")
        h, w = kare.shape[:2]
        self.kamera = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
        self.t0, self.son_ms = time.time(), -1
        self.son_gozler = None                          # son karenin normalize göz görüntüleri (klavye kullanır)
        self.son_kare = None

    def model_degistir(self):
        self.aktif = "A" if self.aktif == "B3" else "B3"
        if self.aktif not in self.tahminciler:
            self.tahminciler[self.aktif] = demo.Tahminci(self.aktif)

    def oku(self):
        ok, kare = self.kap.read()
        if not ok:
            return None, None, None
        self.son_ms = max(int((time.time() - self.t0) * 1000), self.son_ms + 1)
        noktalar = self.bul(kare, self.son_ms)
        if noktalar is None:
            self.son_gozler = self.son_kare = None
            return kare, None, None
        sonuc, self.son_gozler = demo.kare_isle(kare, noktalar, self.kamera, self.tahminciler[self.aktif])
        self.son_kare = demo.kare_isle.son            # (gözler, kafalar, M'ler, sağ göz?) — klavyede model seçimi için
        g = np.mean([g for _, _, g in sonuc], axis=0); g /= np.linalg.norm(g)
        hR, _ = demo.kafa_pozu(noktalar, self.kamera)
        kafa = np.degrees(demo.kafa_2d(hR))
        # kameradaki önizlemeye bakış oku
        orta3d = np.mean([m3d for _, m3d, _ in sonuc], axis=0)
        demo.ok_ciz(kare, orta3d, g, self.kamera, 180, (60, 220, 60), 6)
        return kare, np.array(demo.bakis_aci(g)), kafa

    def kapat(self):
        self.kap.release()


# ============================================================ kalibrasyon → kumanda
class Kumanda:
    """Kalibrasyonla ölçülen bakış/kafa aralığını [-1, 1] kumandaya çevirir."""
    NOKTALAR = [("ORTAYA", (0.5, 0.5)), ("SAĞA", (0.92, 0.5)), ("SOLA", (0.08, 0.5)),
                ("YUKARI", (0.5, 0.1)), ("AŞAĞI", (0.5, 0.9))]
    KAFA_ARALIK = (12.0, 15.0)                        # kafa modu: ±12° dikey, ±15° yatay = tam kumanda

    def __init__(self):
        self.kal = None                               # {"ORTAYA": (bakış, kafa), ...}
        self.mod = "BAKIŞ"
        self.x = self.y = 0.0                         # yumuşatılmış kumanda
        self.varsayilan = False                       # kalibrasyon yerine varsayılan aralık kullanılıyor mu
        self.ters = False                             # x tuşu: sağ/sol yönünü ters çevir
        self.dikey = False                            # v tuşu: yukarı/aşağı hareketi aç
        self.olu_bolge_esigi = {"BAKIŞ": 0.08, "KAFA": 0.15}   # klavyede 0 yapılır
        self.gecmis_x, self.gecmis_y = deque(maxlen=7), deque(maxlen=7)   # medyan süzgeci (göz kırpma vb.)

    @staticmethod
    def _olu_bolge(v, esik=0.18):
        """Ortaya yakın küçük oynamaları sıfırla, kalan aralığı yeniden [-1, 1]'e yay."""
        if abs(v) < esik:
            return 0.0
        return math.copysign((abs(v) - esik) / (1 - esik), v)

    @staticmethod
    def _parca(v, orta, uc_pos, uc_neg):
        """v'yi ortaya göre iki yönde ayrı ayrı ölçekle (sağ/sol aralıkları farklı olabilir)."""
        if (v - orta) * (uc_pos - orta) >= 0:
            return np.clip((v - orta) / (uc_pos - orta + 1e-6), 0, 1.3)
        return -np.clip((v - orta) / (uc_neg - orta - 1e-6), 0, 1.3)

    def guncelle(self, bakis, kafa):
        if bakis is None or self.kal is None:
            return
        if self.mod == "BAKIŞ":
            o, s, l, u, a = (self.kal[k][0] for k in ["ORTAYA", "SAĞA", "SOLA", "YUKARI", "AŞAĞI"])
            # Kalibrasyon güvenilmezse (aralık < 2° ya da yön ters) geometriden varsayılan aralık:
            # kişi kendi sağına bakınca bakış yaw'ı artar, aşağı bakınca pitch azalır.
            s1 = s[1] if s[1] - o[1] > 1 else o[1] + 5
            l1 = l[1] if o[1] - l[1] > 1 else o[1] - 5
            a0 = a[0] if o[0] - a[0] > 1 else o[0] - 4
            u0 = u[0] if u[0] - o[0] > 1 else o[0] + 4
            # kalibrasyon aralığının %70'ine bakınca tam kumanda (model uç açıları ortalamaya sıkıştırıyor)
            s1, l1 = o[1] + 0.7 * (s1 - o[1]), o[1] + 0.7 * (l1 - o[1])
            a0, u0 = o[0] + 0.7 * (a0 - o[0]), o[0] + 0.7 * (u0 - o[0])
            self.varsayilan = (s1, l1, a0, u0) != (s[1], l[1], a[0], u[0])
            hx = self._parca(bakis[1], o[1], s1, l1)
            hy = self._parca(bakis[0], o[0], a0, u0)
        else:
            # Geometriden: kişi başını kendi sağına çevirince kafa yaw'ı artar, başını eğince pitch azalır.
            o = self.kal["ORTAYA"][1]
            hx = np.clip((kafa[1] - o[1]) / self.KAFA_ARALIK[1], -1.3, 1.3)
            hy = np.clip(-(kafa[0] - o[0]) / self.KAFA_ARALIK[0], -1.3, 1.3)
        if self.ters:
            hx = -hx
        self.gecmis_x.append(float(np.clip(hx, -1, 1))); self.gecmis_y.append(float(np.clip(hy, -1, 1)))
        esik = self.olu_bolge_esigi[self.mod]
        hx = self._olu_bolge(float(np.median(self.gecmis_x)), esik)
        hy = self._olu_bolge(float(np.median(self.gecmis_y)), esik) if self.dikey else 0.0
        a = 0.2                                       # üstel yumuşatma
        self.x = (1 - a) * self.x + a * hx
        self.y = (1 - a) * self.y + a * hy
