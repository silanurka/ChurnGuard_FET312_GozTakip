"""
09_veri_topla.py — Kendi kameranla kişisel bakış verisi toplama
FET312 · ChurnGuard

NEDEN: MPIIGaze laptop kullanımı sırasında toplandığı için aşağı ve uçlara (özellikle sağ alt köşe) bakış örnekleri
çok az (15°'den fazla aşağı + 10°'den fazla sağ: verinin %1,8'i). Model bu açıları "içeri çekiyor".
Burada senin yüzün, kameran ve ışığınla, ekranın her yerini (köşeler dahil) kapsayan etiketli veri toplanır.
10_ince_ayar.py bu veriyle B3 modeline ince ayar yapar.

ÇALIŞTIRMA:  VERI_TOPLA.bat   ya da   python 09_veri_topla.py --ekran 15.6
    --ekran : ekranının köşegeni (inç). Laptop ekranı genelde 14, 15.6 ya da 16 inçtir.
    --tur   : kaç tur (varsayılan 2). Her tur ≈ 70 saniye.
    --kisi  : kişi kodu (ben, K2, K3...). Başka kişilerin verisini de toplarken her kişiye farklı kod ver.
              Başkalarının yüz görüntüleri kaydedildiği için önce izinlerini al; kisisel_veri/ GitHub'a yüklenmez.

NASIL ETİKETLENİR:
  1. Kırmızı nokta ekranda 7×5'lik bir ızgaranın 35 noktasını rastgele sırayla gezer. Sen noktaya bakarsın.
  2. Noktanın ekrandaki konumu → milimetre (ekran köşegeninden) → kamera koordinatı. Kamera ekranın üst ortasında,
     ekran düzlemi kameranın düzleminde kabul edilir. Kameranın x ekseni görüntünün sağına (= senin soluna) baktığı için
     ekranın sağı kamera uzayında −x'tir.
  3. Gözün 3B konumu (06'daki solvePnP) → gerçek bakış yönü = hedef − göz.
  4. Bu yön, eğitim verisindeki gibi normalize uzaya döndürülür (M = S·R) ve sağ göz aynalanır.
  Böylece kaydedilen veri MPIIGaze ile birebir aynı biçimdedir: göz (36×60 uint8), bakış (3), kafa (2, radyan).

  Kameranın iç parametreleri yaklaşık olduğu için etiketlerde küçük sistematik hata olabilir. Bu, canlı kullanımda
  da aynı şekilde oluştuğu için ince ayar bunu da öğrenir (ölçüm ve kullanım aynı hattan geçiyor).

Başlatma: yüz 5 sn görününce tur kendiliğinden başlar (ya da boşluk / fare tıklaması).
Çıkış: ESC ya da Alt+F4 (o ana kadar toplanan veri kaydedilir).
"""
import argparse, importlib, os, random, sys, time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

KLASOR = Path(__file__).resolve().parent
sys.path.insert(0, str(KLASOR))
demo = importlib.import_module("06_canli_demo")
klavye = importlib.import_module("08_goz_klavye")       # goz_acikligi (göz kırpma karelerini ayıklamak için)

IZGARA = (7, 5)                                          # sütun × satır
KENAR = 0.03                                             # noktalar ekran kenarına bu oranda yaklaşır (köşeler dahil)
NOKTA_SURE, OTURMA = 1.9, 0.6                            # her nokta: toplam süre, gözün yerleşme süresi (kayıt yok)


def nokta_listesi():
    """7×5 ızgara: (nokta_no, fx, fy) — fx, fy ekran oranı (0 = sol/üst, 1 = sağ/alt)."""
    xs = np.linspace(KENAR, 1 - KENAR, IZGARA[0])
    ys = np.linspace(KENAR, 1 - KENAR, IZGARA[1])
    return [(j * IZGARA[0] + i, float(xs[i]), float(ys[j])) for j in range(IZGARA[1]) for i in range(IZGARA[0])]


def hedef_3d(px, py, G, Y, mm_px, kamera_ofset_mm):
    """Ekran pikselinden kamera uzayında 3B nokta (mm). Kamera üst ortada, y aşağı, ekranın sağı = kamera −x."""
    return np.array([-(px - G / 2) * mm_px, py * mm_px + kamera_ofset_mm, 0.0])


def ornek_cikar(bgr, noktalar, kamera, hedef):
    """Bir kareden iki göz örneği. Döndürür: gozler (2,36,60), bakislar (2,3), kafalar (2,2), taraf (2,)
    Biçim 01_veri_hazirlama.ipynb ile aynı: taraf 1 = kişinin sağ gözü (aynalanmış)."""
    gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hR, t = demo.kafa_pozu(noktalar, kamera)
    yuz3d = hR @ demo.YUZ_MODELI + t.reshape(3, 1)
    gozler, bakislar, kafalar, taraflar = [], [], [], []
    for sutunlar, sag_goz in [((0, 1), True), ((2, 3), False)]:
        merkez = yuz3d[:, list(sutunlar)].mean(axis=1)
        goz, hR_n, M = demo.goz_normalize(gri, hR, merkez, kamera)
        g = hedef - merkez
        g = M @ (g / np.linalg.norm(g)); g /= np.linalg.norm(g)     # kamera uzayı → normalize uzay
        k2 = demo.kafa_2d(hR_n)
        if sag_goz:                                                   # eğitimdeki gibi aynala
            goz, g, k2 = goz[:, ::-1], g * np.array([-1, 1, 1]), k2 * np.array([1, -1])
        gozler.append(np.ascontiguousarray(goz)); bakislar.append(g); kafalar.append(k2); taraflar.append(int(sag_goz))
    return np.stack(gozler), np.stack(bakislar), np.stack(kafalar), np.array(taraflar)


def main():
    ap = argparse.ArgumentParser(description="Kişisel bakış verisi toplama")
    ap.add_argument("--ekran", default="15.6", help="ekran köşegeni (inç); 15,6 da yazılabilir")
    ap.add_argument("--kamera_ofset", type=float, default=10.0, help="kamera merceği ile ekranın üst kenarı arası (mm)")
    ap.add_argument("--tur", type=int, default=2)
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--kisi", default="ben", help="kişi kodu (ör. ben, K2, K3) — her kişi için farklı")
    arg = ap.parse_args()
    arg.kisi = "".join(c for c in arg.kisi if c.isalnum() or c in "-_") or "ben"   # dosya adında güvenli
    try:                                                 # "15,6" (Türkçe virgül) de kabul edilir
        arg.ekran = float(str(arg.ekran).replace(",", "."))
        if not 7 <= arg.ekran <= 60:
            raise ValueError
    except ValueError:
        print(f"Ekran boyutu anlaşılamadı ('{arg.ekran}') → 15.6 inç kabul edildi.")
        arg.ekran = 15.6

    if os.name == "nt":                                  # Windows ölçeklendirmesi (%125 vb.) gerçek piksel boyutunu gizlemesin
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    bul = demo.landmarker_kur()
    kap = cv2.VideoCapture(arg.kamera, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(arg.kamera)
    kap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); kap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, kare = kap.read()
    if not ok or kare is None:
        raise SystemExit("Kamera açılamadı. Başka bir uygulama kullanıyor olabilir (demo/klavyeyi kapatın).")
    h, w = kare.shape[:2]
    kamera = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)

    pygame.init()
    # Kenarsız, ekranı tamamen kaplayan pencere (gerçek FULLSCREEN Windows'ta bazen klavye odağını alamıyor).
    # Nokta konumu yine gerçek ekran konumuna eşit olur.
    try:
        G, Y = pygame.display.get_desktop_sizes()[0]
    except Exception:
        bilgi = pygame.display.Info(); G, Y = bilgi.current_w, bilgi.current_h
    os.environ["SDL_VIDEO_WINDOW_POS"] = "0,0"
    ekran = pygame.display.set_mode((G, Y), pygame.NOFRAME)
    pygame.display.set_caption("FET312 · Kisisel veri toplama")
    if os.name == "nt":                                  # pencereyi öne getir ve klavye odağını ver
        try:
            import ctypes
            hwnd = pygame.display.get_wm_info()["window"]
            ctypes.windll.user32.ShowWindow(hwnd, 5)
            ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass
    G, Y = ekran.get_size()
    mm_px = arg.ekran * 25.4 / np.hypot(G, Y)
    print(f"Ekran {G}×{Y} px, {arg.ekran}\" → {G * mm_px:.0f}×{Y * mm_px:.0f} mm ({mm_px:.3f} mm/px)")
    yazi = lambda b, kalin=False: pygame.font.SysFont("segoeui,arial,dejavusans", b, bold=kalin)
    F_B, F_O, F_K = yazi(40, True), yazi(26), yazi(20)
    saat = pygame.time.Clock()
    t0, son_ms = time.time(), -1

    kayit = {k: [] for k in ["goruntu", "bakis", "kafa", "taraf", "nokta", "tur", "ear", "kare", "hedef_px"]}
    kare_no = 0

    def kamera_oku():
        nonlocal son_ms
        ok, kare = kap.read()
        if not ok:
            return None, None
        son_ms = max(int((time.time() - t0) * 1000), son_ms + 1)
        return kare, bul(kare, son_ms)

    def bekle_ekrani(baslik, satirlar):
        """Yüz 5 sn kesintisiz görünürse kendiliğinden başlar (tuş gerekmez). Boşluk ya da fare tıklaması hemen başlatır.
        ESC → False."""
        yuz_t0 = None
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                    return False
                if (e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE) or e.type == pygame.MOUSEBUTTONDOWN:
                    return True
            _, noktalar = kamera_oku()
            yuz_t0 = (yuz_t0 or time.time()) if noktalar is not None else None
            kalan = 5 - (time.time() - yuz_t0) if yuz_t0 else None
            if kalan is not None and kalan <= 0:
                return True
            ekran.fill((18, 20, 28))
            s = F_B.render(baslik, True, (240, 240, 240)); ekran.blit(s, s.get_rect(center=(G // 2, Y // 2 - 140)))
            for i, satir in enumerate(satirlar):
                s = F_O.render(satir, True, (200, 205, 215)); ekran.blit(s, s.get_rect(center=(G // 2, Y // 2 - 60 + 42 * i)))
            durum, renk = ((f"Yüz görünüyor ✓   {int(kalan) + 1} sn içinde başlıyor...", (90, 210, 120)) if kalan is not None
                           else ("Yüz görünmüyor! Kameraya dön.", (230, 80, 80)))
            s = F_O.render(durum, True, renk); ekran.blit(s, s.get_rect(center=(G // 2, Y - 120)))
            pygame.display.flip(); saat.tick(30)

    devam = True
    for tur in range(arg.tur):
        aciklama = (["Başını sabit tut, sadece gözlerinle noktayı takip et."] if tur == 0 else
                    ["Bu turda başını doğal şekilde biraz oynatabilirsin,", "ama gözün hep noktada olsun."])
        devam = bekle_ekrani(f"Tur {tur + 1}/{arg.tur}",
                             aciklama + ["Kırmızı nokta küçülürken merkezine bak. Göz kırpabilirsin, o kareler atılır.",
                                         "Normal oturduğun mesafede otur. Yüzün görününce 5 sn sonra kendiliğinden başlar.",
                                         "Çıkmak için ESC (çalışmazsa Alt+F4)."])
        if not devam:
            break
        noktalar_sirasi = nokta_listesi()
        random.Random(1000 + tur).shuffle(noktalar_sirasi)
        for n_i, (no, fx, fy) in enumerate(noktalar_sirasi):
            px, py = fx * G, fy * Y
            hedef = hedef_3d(px, py, G, Y, mm_px, arg.kamera_ofset)
            ts = time.time()
            while (gecen := time.time() - ts) < NOKTA_SURE:
                for e in pygame.event.get():
                    if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                        devam = False
                if not devam:
                    break
                kare, noktalar = kamera_oku()
                if kare is not None and noktalar is not None and gecen > OTURMA:
                    try:
                        gz, bk, kf, tr = ornek_cikar(kare, noktalar, kamera, hedef)
                    except Exception:
                        gz = None
                    if gz is not None:
                        ear = klavye.goz_acikligi(bul.son_tum) if bul.son_tum is not None else np.nan
                        for k in range(2):
                            kayit["goruntu"].append(gz[k]); kayit["bakis"].append(bk[k]); kayit["kafa"].append(kf[k])
                            kayit["taraf"].append(tr[k]); kayit["nokta"].append(no); kayit["tur"].append(tur)
                            kayit["ear"].append(ear); kayit["kare"].append(kare_no); kayit["hedef_px"].append((fx, fy))
                        kare_no += 1
                # çizim: küçülen kırmızı nokta + ortada siyah merkez
                ekran.fill((18, 20, 28))
                r = int(26 - 16 * min(gecen / NOKTA_SURE, 1))
                pygame.draw.circle(ekran, (230, 60, 60), (int(px), int(py)), r)
                pygame.draw.circle(ekran, (10, 10, 10), (int(px), int(py)), 3)
                s = F_K.render(f"tur {tur + 1}/{arg.tur} · nokta {n_i + 1}/{len(noktalar_sirasi)} · {kare_no} kare"
                               + ("" if noktalar is not None else " · YÜZ GÖRÜNMÜYOR"), True, (120, 125, 140))
                ekran.blit(s, s.get_rect(center=(G // 2, Y // 2)))
                pygame.display.flip(); saat.tick(60)
            if not devam:
                break
        if not devam:
            break

    kap.release()
    pygame.quit()
    if not kayit["goruntu"]:
        print("Hiç veri toplanmadı.")
        return
    # göz kırpma karelerini at: açıklık oranı, oturumun ortanca değerinin %60'ının altındaysa
    ear = np.array(kayit["ear"], dtype=float)
    esik = 0.6 * np.nanmedian(ear)
    tut = ~(ear < esik)
    veri = {k: np.array(v)[tut] for k, v in kayit.items()}
    veri["goruntu"] = veri["goruntu"].astype(np.uint8)
    veri["bakis"] = veri["bakis"].astype(np.float32); veri["kafa"] = veri["kafa"].astype(np.float32)
    veri["ekran_px"] = np.array([G, Y]); veri["mm_px"] = np.array(mm_px); veri["kisi"] = np.array(arg.kisi)
    hedef_klasor = KLASOR / "kisisel_veri"; hedef_klasor.mkdir(exist_ok=True)
    yol = hedef_klasor / f"oturum_{arg.kisi}_{datetime.now():%Y%m%d_%H%M%S}.npz"
    np.savez_compressed(yol, **veri)
    p, y_ = zip(*[demo.bakis_aci(g * np.array([-1 if t else 1, 1, 1])) for g, t in zip(veri["bakis"], veri["taraf"])])
    print(f"Kaydedildi: {yol.name} · {len(veri['bakis'])} göz örneği ({(~tut).sum()} göz kırpma örneği atıldı)")
    print(f"Bakış aralığı (normalize uzay): pitch {np.min(p):.0f}…{np.max(p):.0f}°, yaw {np.min(y_):.0f}…{np.max(y_):.0f}°")
    print("Sıradaki adım: INCE_AYAR.bat (ya da python 10_ince_ayar.py)")


if __name__ == "__main__":
    main()
