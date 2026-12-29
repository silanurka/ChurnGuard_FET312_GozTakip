"""
08_goz_klavye.py — Gözle yazı yazma: bakışla kutu seç, gözünü kapalı tutarak "bas"
FET312 · ChurnGuard

İmleci projede eğitilen bakış modeli yönetir (varsayılan Model B3). 06_canli_demo.py'deki doğrulanmış
normalizasyon ve 07_bakis_kontrol.py'deki kalibrasyon/kumanda kodu aynen kullanılır.

Nasıl çalışır (iki adımlı seçim — engelli kullanıcılar için yapılan göz klavyelerindeki gibi):
  1. Ekran büyük kutulara bölünür; her kutuda birkaç harf vardır.
  2. Kutuya bak, gözünü ~0,5 saniye kapalı tut → kutu açılır, içindeki harfler yine büyük kutulara dağılır.
  3. Harfin kutusuna bak, gözünü kapalı tut → harf yazılır. "← GERİ" kutusu bir üst adıma döner.
  Doğal göz kırpmaları (< 0,5 sn) yok sayılır.

Çalıştırma (GözPusulsa klasöründe):
    python 08_goz_klavye.py              # Model B3
    python 08_goz_klavye.py --model A
    (Windows'ta KLAVYE_BASLAT.bat dosyasına çift tıklamak da olur.)

Kişiye özel kalibrasyon: 9 noktalı kalibrasyonda modelin son katman öncesi öznitelikleri (B3: göz başına 512)
toplanır ve bunlardan ekran konumuna kişiye özel bir Ridge regresyonu öğrenilir (alpha, bir noktayı dışarıda
bırakan çapraz doğrulamayla seçilir). Yalnızca modelin bakış açılarını kullanan doğrusal eşlemeden daha iyiyse kullanılır.

Tuşlar:
    + / -   kutu sayısını değiştir (4 → 6 → 8 → 9 → 12)
    t       İSABET TESTİ: rastgele bir kutu sarı yanar, ona bakıp gözünü kapat; doğru seçim oranı ölçülür
    k       kontrol: BAKIŞ ↔ KAFA     x = sağ/sol ters     c = yeniden kalibrasyon     m = model (A / B3)
    Enter   seçimi tuşla yap (deneme için)     Backspace = son harfi sil     q / Esc = çık
"""
import argparse, importlib, math, os, random, sys, time
from collections import deque
from pathlib import Path

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame
import cv2

KLASOR = Path(__file__).resolve().parent
sys.path.insert(0, str(KLASOR))
kontrol = importlib.import_module("07_bakis_kontrol")   # BakisKaynagi, Kumanda (kalibrasyon → [-1, 1] kumanda)
demo = kontrol.demo                                       # 06_canli_demo: Tahminci, toplu_bakis

G, Y = 1280, 800
METIN_Y = 150                                         # üstteki yazı alanının yüksekliği
KAM_G, KAM_Y = 224, 126
IZGARALAR = {4: (2, 2), 6: (2, 3), 8: (2, 4), 9: (3, 3), 12: (3, 4)}   # kutu sayısı → (satır, sütun)
KAPALI_SURE = 0.5                                     # gözü bu kadar kapalı tutmak = "bas"
KUTU_GECIS = 0.35                                     # imleç yeni kutuda bu kadar kalınca vurgu değişir (histerezis)
KAL_SURE, KAL_OTURMA = 2.5, 0.7                       # her kalibrasyon noktası: toplam süre ve gözün yerleşme süresi
RIDGE_ALPHALAR = [1, 10, 100, 1000, 10000]
# 9 noktalı kalibrasyon (3×3). Ortadaki artı dört kenar ortası, kafa modunun 5 noktalı kalibrasyonuna da veri verir.
KAL_NOKTALARI = [(fx, fy) for fy in (0.1, 0.5, 0.9) for fx in (0.1, 0.5, 0.9)]
KUMANDA_ADLARI = {(0.5, 0.5): "ORTAYA", (0.9, 0.5): "SAĞA", (0.1, 0.5): "SOLA", (0.5, 0.1): "YUKARI", (0.5, 0.9): "AŞAĞI"}
ALFABE = list("ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ") + ["␣", ".", "?", "⌫"]
ETIKET = {"␣": "BOŞLUK", "⌫": "SİL"}          # tek başına kutuda
ETIKET_KISA = {"␣": "BOŞ", "⌫": "SİL"}        # grup kutusunda (simge yazı tipinde olmayabilir)
RENK = dict(arka=(14, 17, 28), kutu=(34, 40, 58), kutu_ust=(52, 92, 160), cizgi=(80, 90, 115),
            yazi=(236, 239, 245), soluk=(150, 158, 175), yesil=(90, 220, 120), sari=(250, 205, 80),
            kirmizi=(240, 95, 85), mavi=(110, 170, 255))

# MediaPipe yüz noktası indeksleri: göz açıklık oranı (EAR) için her gözden 6 nokta
# sıra: köşe, üst-1, üst-2, köşe, alt-2, alt-1  (Soukupová ve Čech, 2016)
GOZ_EAR = [(33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)]


def goz_acikligi(tum):
    """İki gözün ortalama açıklık oranı: (|p2-p6| + |p3-p5|) / (2·|p1-p4|). Göz kapanınca ~0'a iner."""
    oranlar = []
    for p1, p2, p3, p4, p5, p6 in GOZ_EAR:
        a = np.linalg.norm(tum[p2] - tum[p6]) + np.linalg.norm(tum[p3] - tum[p5])
        oranlar.append(a / (2 * np.linalg.norm(tum[p1] - tum[p4]) + 1e-6))
    return float(np.mean(oranlar))


def esleme_ogren(bakislar, hedefler):
    """Kalibrasyon: bakış (pitch, yaw) → ekran (x, y) doğrusal eşlemesi, en küçük kareler.
    [yaw, pitch, 1] · W = [x, y]. Hem ölçeği hem yönü (ayna/ters) hem de eksenler arası etkileşimi kendisi öğrenir."""
    X = np.column_stack([bakislar[:, 1], bakislar[:, 0], np.ones(len(bakislar))])
    W, *_ = np.linalg.lstsq(X, hedefler, rcond=None)
    hata = np.linalg.norm(X @ W - hedefler, axis=1).mean()
    return W, hata


def ridge_ogren(X, Y, alpha):
    """Standartlaştırılmış Ridge regresyonu, ikili (dual) çözüm: örnek sayısı öznitelik sayısından az olduğunda hızlı."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs, ym = (X - mu) / sd, Y.mean(0)
    A = np.linalg.solve(Xs @ Xs.T + alpha * np.eye(len(X)), Y - ym)
    return mu, sd, Xs.T @ A, ym


def ridge_tahmin(m, X):
    mu, sd, W, ym = m
    return ((np.atleast_2d(X) - mu) / sd) @ W + ym


def nokta_disarida_cv(X, Y, grup, ogren, tahmin):
    """Bir kalibrasyon noktasını tümüyle dışarıda bırakarak hata (px): o noktanın kareleri eğitimde hiç görülmez."""
    hatalar = []
    for g in np.unique(grup):
        m = ogren(X[grup != g], Y[grup != g])
        hatalar.append(np.linalg.norm(tahmin(m, X[grup == g]) - Y[grup == g], axis=1))
    return float(np.concatenate(hatalar).mean())


def gruplara_bol(ogeler, k):
    """Öğeleri sırayı bozmadan k gruba olabildiğince eşit böl."""
    k = min(k, len(ogeler))
    boy, artan = divmod(len(ogeler), k)
    gruplar, i = [], 0
    for j in range(k):
        n = boy + (1 if j < artan else 0)
        gruplar.append(ogeler[i:i + n]); i += n
    return gruplar


def bip(frekans=880, sure=0.12):
    """Seçim sesi (göz kapalıyken seçimin yapıldığını duymak için). Ses aygıtı yoksa sessizce geçer."""
    try:
        oran = pygame.mixer.get_init()[0]
        t = np.linspace(0, sure, int(oran * sure), endpoint=False)
        dalga = (np.sin(2 * np.pi * frekans * t) * 12000 * np.minimum(1, (sure - t) * 40)).astype(np.int16)
        kanal = pygame.mixer.get_init()[2]
        pygame.sndarray.make_sound(np.repeat(dalga[:, None], kanal, axis=1) if kanal > 1 else dalga).play()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser(description="Gözle yazı yazma")
    ap.add_argument("--model", choices=["A", "B3"], default="B3")
    ap.add_argument("--kamera", type=int, default=0)
    ap.add_argument("--kutu", type=int, choices=sorted(IZGARALAR), default=6)
    arg = ap.parse_args()

    pygame.init()
    try:
        pygame.mixer.init()
    except Exception:
        pass
    ekran = pygame.display.set_mode((G, Y))
    pygame.display.set_caption("FET312 ChurnGuard · Gözle Klavye")
    yazi = lambda b, kalin=False: pygame.font.SysFont("segoeui,arial,dejavusans", b, bold=kalin)
    F_DEV, F_BUYUK, F_ORTA, F_KUCUK = yazi(56, True), yazi(38, True), yazi(24, True), yazi(18)
    saat = pygame.time.Clock()

    def yaz(metin, font, renk, merkez=None, sol_ust=None):
        s = font.render(metin, True, renk)
        ekran.blit(s, s.get_rect(center=merkez) if merkez else s.get_rect(topleft=sol_ust))

    ekran.fill(RENK["arka"]); yaz("Model ve kamera yükleniyor...", F_ORTA, RENK["yazi"], merkez=(G // 2, Y // 2))
    pygame.display.flip()
    kaynak = kontrol.BakisKaynagi(arg.model, arg.kamera)
    kumanda = kontrol.Kumanda()
    kumanda.dikey = True
    kumanda.olu_bolge_esigi = {"BAKIŞ": 0.0, "KAFA": 0.0}

    son_bakislar = deque(maxlen=6)                      # sabit bakış kontrolü için son kareler
    durum, kal_i, kal_t0, kal_ornek, ear_ornek = "KALIBRASYON", 0, time.time(), [], []
    kal_sira, kal_s, kal_tur, kal_nokta = list(range(len(KAL_NOKTALARI))), 0, 0, {}
    son_bakislar.clear()
    kal_bakis, kal_hedef = [], []                       # 9 noktanın ortanca bakışı ve ekran konumu
    W_esleme, kal_hatasi = None, None
    oz_X, oz_Y, oz_g, b_X = [], [], [], []              # kare bazında: öznitelik vektörü, hedef, nokta no, bakış
    kisisel, esleme_turu = None, "doğrusal"             # kişiye özel Ridge modeli (modelin öznitelikleri → ekran)
    kal_kareler = []                                    # kalibrasyon kareleri (gözler, kafalar, M, sağ göz?) — model seçimi
    # Aday modeller: kişisel ince ayarlı B3 varsa hem o hem orijinal B3 denenir; kalibrasyonda bu kişide hangisi
    # daha iyiyse o seçilir (yeni kişi testinde ince ayar 12 kişinin 10'unda iyileştirdi, gözlüklü kişide kötüleştirdi).
    adaylar = {}
    if arg.model == "B3" and kaynak.tahminciler["B3"].kisisel:
        adaylar = {"kişisel B3": kaynak.tahminciler["B3"],
                   "orijinal B3": demo.Tahminci("B3", kisisel=False)}
    model_adi = "kişisel B3" if adaylar else arg.model

    def ozellik_vektoru():
        """Modelin iki gözden çıkardığı öznitelikler + bakış açıları + kafa açıları (derece)."""
        gozler = kaynak.son_gozler
        if gozler is None:
            return None
        f = kaynak.tahminciler[kaynak.aktif].oznitelik(np.stack(gozler)).ravel()
        return np.concatenate([f, bakis, kafa])

    def eslemeleri_dene(Xb, Xo, Y_, g):
        """Doğrusal ve kişiye özel (Ridge) eşleme, nokta dışarıda çapraz doğrulama. Döndürür: (hata, tür, model)."""
        dog_ogren = lambda X, Y: esleme_ogren(X, Y)[0]
        dog_tahmin = lambda W, X: np.column_stack([X[:, 1], X[:, 0], np.ones(len(X))]) @ W
        sonuclar = [(nokta_disarida_cv(Xb, Y_, g, dog_ogren, dog_tahmin), "doğrusal", None)]
        for a in RIDGE_ALPHALAR:
            sonuclar.append((nokta_disarida_cv(Xo, Y_, g, lambda X, Y, a=a: ridge_ogren(X, Y, a), ridge_tahmin),
                             "kişiye özel", a))
        return min(sonuclar, key=lambda t: t[0])

    def kalibrasyonu_bitir():
        nonlocal W_esleme, kal_hatasi, kisisel, esleme_turu, model_adi
        Y_, g = np.array(oz_Y, dtype=float), np.array(oz_g)
        if adaylar and len(kal_kareler) == len(Y_):
            # her aday modelle aynı kalibrasyon karelerinden bakış + öznitelik → en iyi (model, eşleme)
            kafa_d = np.array(oz_X)[:, -2:]
            en_iyi = None
            for ad, t in adaylar.items():
                b_, f_ = demo.toplu_bakis(t, kal_kareler)
                hata, tur, a = eslemeleri_dene(b_, np.hstack([f_, b_, kafa_d]), Y_, g)
                print(f"  {ad}: {hata:.0f} px ({tur})")
                if en_iyi is None or hata < en_iyi[0]:
                    en_iyi = (hata, tur, a, ad, b_, np.hstack([f_, b_, kafa_d]))
            hata, tur, a, model_adi, Xb, Xo = en_iyi
            kaynak.tahminciler["B3"] = adaylar[model_adi]
        else:
            Xb, Xo = np.array(b_X), np.array(oz_X)
            hata, tur, a = eslemeleri_dene(Xb, Xo, Y_, g)
        W_esleme, _ = esleme_ogren(Xb, Y_)
        kisisel = ridge_ogren(Xo, Y_, a) if tur == "kişiye özel" else None
        esleme_turu, kal_hatasi = tur, hata
        print(f"Kalibrasyon: model {model_adi}, eşleme {tur}, tahmini hata {hata:.0f} px ({len(Y_)} kare)")

    ear_taban = None                                   # gözler açıkken ölçülen açıklık oranı
    ham_imlec = deque(maxlen=9)                        # ortanca süzgeci
    aday_kutu, aday_t, etkin_kutu = None, 0.0, 0
    kutu_n = arg.kutu
    metin = ""
    yol = []                                           # seçilen grupların yığını (iki adımlı seçim)
    gecmis_kutu = deque(maxlen=60)                     # (zaman, kutu) — göz kapanmadan hemen önceki kutu
    kapali_bas, secildi = None, False
    test, hedef, sonuc_test = False, None, {}           # isabet testi
    son_secim_t, son_secim_bilgi = 0.0, ""

    def secenekler():
        """Şu anki adımın kutuları: her kutu bir öğe listesi; kökte değilse son kutu GERİ."""
        ogeler = ALFABE if not yol else yol[-1]
        kapasite = kutu_n if not yol else kutu_n - 1
        if len(ogeler) <= kapasite:
            kutular = [[o] for o in ogeler]
        else:
            kutular = gruplara_bol(ogeler, kapasite)
        if yol:
            kutular.append(["GERİ"])
        return kutular

    def kutu_dikdortgeni(i):
        sat, sut = IZGARALAR[kutu_n]
        bosluk = 14
        w = (G - bosluk * (sut + 1)) / sut
        h = (Y - METIN_Y - 40 - bosluk * (sat + 1)) / sat
        r, c = divmod(i, sut)
        return pygame.Rect(int(bosluk + c * (w + bosluk)), int(METIN_Y + bosluk + r * (h + bosluk)), int(w), int(h))

    def imlecin_kutusu(px, py):
        sat, sut = IZGARALAR[kutu_n]
        c = int(np.clip(px / G * sut, 0, sut - 1))
        r = int(np.clip((py - METIN_Y) / (Y - METIN_Y - 40) * sat, 0, sat - 1))
        return r * sut + c

    def sec(i):
        nonlocal metin, yol, hedef, son_secim_t, son_secim_bilgi
        kutular = secenekler()
        son_secim_t = time.time()
        if test:                                       # isabet testi: yalnızca say, yazma
            if hedef is not None:
                dogru, toplam = sonuc_test.get(kutu_n, (0, 0))
                sonuc_test[kutu_n] = (dogru + (i == hedef), toplam + 1)
                son_secim_bilgi = "DOĞRU" if i == hedef else "YANLIŞ"
                bip(1100 if i == hedef else 330)
            hedef = random.randrange(kutu_n)
            return
        if i >= len(kutular):
            return
        secilen = kutular[i]
        if secilen == ["GERİ"]:
            yol.pop(); bip(520); son_secim_bilgi = "geri"; return
        if len(secilen) == 1:
            o = secilen[0]
            if o == "⌫":
                metin = metin[:-1]
            elif o == "␣":
                metin += " "
            else:
                metin += o
            yol = []; bip(990); son_secim_bilgi = f"'{ETIKET.get(o, o)}' yazıldı"
        else:
            yol.append(secilen); bip(700); son_secim_bilgi = "grup açıldı"

    imlec = (G / 2, (Y + METIN_Y) / 2)
    calisiyor = True
    while calisiyor:
        saat.tick(30)
        simdi = time.time()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                calisiyor = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_q, pygame.K_ESCAPE):
                    calisiyor = False
                elif (e.unicode in ("+", "-", "4", "6", "8", "9") or
                      e.key in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS, pygame.K_MINUS, pygame.K_KP_MINUS)):
                    # Türkçe klavyede "+" Shift+4 ile yazılır → tuş kodu yerine yazılan karaktere bakılır.
                    # Rakam tuşları (4, 6, 8, 9) kutu sayısını doğrudan seçer.
                    sira = sorted(IZGARALAR)
                    if e.unicode in ("4", "6", "8", "9"):
                        kutu_n = int(e.unicode)
                    else:
                        arti = e.unicode == "+" or e.key in (pygame.K_PLUS, pygame.K_KP_PLUS, pygame.K_EQUALS)
                        j = sira.index(kutu_n) + (1 if arti else -1)
                        kutu_n = sira[int(np.clip(j, 0, len(sira) - 1))]
                    yol = []; hedef = random.randrange(kutu_n) if test else None
                    etkin_kutu, aday_kutu = 0, None
                elif e.key == pygame.K_t:
                    test = not test; yol = []; hedef = random.randrange(kutu_n) if test else None
                elif e.key == pygame.K_k:
                    kumanda.mod = "KAFA" if kumanda.mod == "BAKIŞ" else "BAKIŞ"
                elif e.key == pygame.K_x:
                    kumanda.ters = not kumanda.ters
                elif e.key == pygame.K_c:
                    durum, kal_i, kal_t0, kal_ornek, ear_ornek = "KALIBRASYON", 0, time.time(), [], []
                    kal_sira, kal_s, kal_tur, kal_nokta = list(range(len(KAL_NOKTALARI))), 0, 0, {}
                    son_bakislar.clear()
                    kal_bakis, kal_hedef, oz_X, oz_Y, oz_g, b_X, kal_kareler = [], [], [], [], [], [], []
                elif e.key == pygame.K_m:
                    kaynak.model_degistir()            # öznitelikler modele özgü → yeniden kalibrasyon
                    durum, kal_i, kal_t0, kal_ornek, ear_ornek = "KALIBRASYON", 0, time.time(), [], []
                    kal_sira, kal_s, kal_tur, kal_nokta = list(range(len(KAL_NOKTALARI))), 0, 0, {}
                    son_bakislar.clear()
                    kal_bakis, kal_hedef, oz_X, oz_Y, oz_g, b_X, kal_kareler = [], [], [], [], [], [], []
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and durum == "KLAVYE":
                    sec(etkin_kutu)
                elif e.key == pygame.K_BACKSPACE:
                    metin = metin[:-1]

        kare_bgr, bakis, kafa = kaynak.oku()
        tum = kaynak.bul.son_tum
        ear = goz_acikligi(tum) if tum is not None else None
        ekran.fill(RENK["arka"])

        if durum == "KALIBRASYON":
            kal_i = kal_sira[kal_s]
            fx, fy = KAL_NOKTALARI[kal_i]
            ad = f"{kal_s + 1}/{len(kal_sira)}"
            gecen = simdi - kal_t0
            nokta = (int(fx * G), int(fy * Y))
            pygame.draw.circle(ekran, RENK["sari"], nokta, 18)
            pygame.draw.circle(ekran, RENK["arka"], nokta, 7)
            pygame.draw.arc(ekran, RENK["sari"], (nokta[0] - 30, nokta[1] - 30, 60, 60), 0,
                            2 * math.pi * min(gecen / KAL_SURE, 1), 4)
            yaz("KALİBRASYON" if kal_tur == 0 else "KALİBRASYON · bazı noktalar tekrar", F_BUYUK, RENK["yazi"],
                merkez=(G // 2, Y // 2 - 110))
            if kal_tur:
                yaz("Bu noktalarda bakış diğerleriyle uyuşmadı. Tam noktanın ortasına bak.", F_KUCUK, RENK["soluk"],
                    merkez=(G // 2, Y // 2 - 25))
            yaz(f"Başını sabit tut, gözlerini açık tut ve sarı noktaya bak ({ad})", F_ORTA, RENK["soluk"],
                merkez=(G // 2, Y // 2 - 60))
            # Sabit bakış: son karelerin hepsi ortancalarına 2,5° yakınsa göz noktaya yerleşmiş sayılır.
            # Göz kayarken, etrafa bakınırken ya da kırparken alınan kareler kaydedilmez.
            if bakis is not None:
                son_bakislar.append(bakis.copy())
            sabit = (len(son_bakislar) >= 4 and
                     np.abs(np.array(son_bakislar) - np.median(son_bakislar, axis=0)).max() < 2.5)
            if bakis is not None and gecen > KAL_OTURMA and sabit:
                kal_ornek.append((bakis.copy(), kafa.copy()))
                if ear is not None:
                    ear_ornek.append(ear)
                v = ozellik_vektoru()
                if v is not None:
                    oz_X.append(v); oz_Y.append((fx * G, fy * Y)); oz_g.append(kal_i); b_X.append(bakis.copy())
                    kal_kareler.append(kaynak.son_kare)
            if gecen >= KAL_SURE:
                if len(kal_ornek) >= 5:                    # yeterli sabit kare yoksa aynı nokta tekrar
                    kal_nokta[kal_i] = (np.median([o[0] for o in kal_ornek], axis=0),
                                        np.median([o[1] for o in kal_ornek], axis=0))
                    kal_s += 1
                kal_t0, kal_ornek = time.time(), []
                son_bakislar.clear()
                tamam = False
                if kal_s == len(kal_sira):
                    # Tutarlılık kontrolü: 9 noktanın bakışı tek bir doğrusal eşlemeye uymalı. Uymayan nokta
                    # (büyük ihtimalle o sırada başka yere bakıldı) tekrar sorulur (en fazla 2 kez).
                    noktalar = sorted(kal_nokta)
                    B = np.array([kal_nokta[i][0] for i in noktalar])
                    H = np.array([(KAL_NOKTALARI[i][0] * G, KAL_NOKTALARI[i][1] * Y) for i in noktalar])
                    W_, _ = esleme_ogren(B, H)
                    art = np.linalg.norm(np.column_stack([B[:, 1], B[:, 0], np.ones(len(B))]) @ W_ - H, axis=1)
                    esik = max(0.12 * G, 2.5 * np.median(art))
                    kotu = [i for i, a in zip(noktalar, art) if a > esik]
                    print(f"Kalibrasyon tutarlılığı (px): " + " ".join(f"{a:.0f}" for a in art)
                          + (f" → tekrar: {[i + 1 for i in kotu]}" if kotu and kal_tur < 2 else ""))
                    if kotu and kal_tur < 2:
                        tut = [gi not in kotu for gi in oz_g]
                        oz_X, oz_Y, b_X, kal_kareler = ([x for x, t in zip(L, tut) if t] for L in (oz_X, oz_Y, b_X, kal_kareler))
                        oz_g = [gi for gi in oz_g if gi not in kotu]
                        for i in kotu:
                            del kal_nokta[i]
                        kal_sira, kal_s, kal_tur = kotu, 0, kal_tur + 1
                    else:
                        if kotu and len(noktalar) - len(kotu) >= 6:
                            # 2 tekrardan sonra hâlâ uymayan nokta sistematik bir sorundur (ör. modelin o yöndeki
                            # bakışı iyi tahmin edemediği köşe) → eşlemeyi bozmasın diye dışarıda bırakılır
                            print(f"  {[i + 1 for i in kotu]}. nokta tutarsız kaldı → eşlemeden çıkarıldı")
                            tut = [gi not in kotu for gi in oz_g]
                            oz_X, oz_Y, b_X, kal_kareler = ([x for x, t in zip(L, tut) if t] for L in (oz_X, oz_Y, b_X, kal_kareler))
                            oz_g = [gi for gi in oz_g if gi not in kotu]
                            for i in kotu:
                                del kal_nokta[i]
                        tamam = True
                if tamam:
                    kal_bakis = [kal_nokta[i][0] for i in sorted(kal_nokta)]
                    kal_hedef = [(KAL_NOKTALARI[i][0] * G, KAL_NOKTALARI[i][1] * Y) for i in sorted(kal_nokta)]
                    kumanda.kal = {KUMANDA_ADLARI[KAL_NOKTALARI[i]]: kal_nokta[i] for i in kal_nokta
                                   if KAL_NOKTALARI[i] in KUMANDA_ADLARI}   # kafa modu için 5 noktalı kalibrasyon
                    if len(kumanda.kal) < len(KUMANDA_ADLARI):
                        kumanda.kal = None                 # eksik nokta varsa kafa modu kalibrasyonsuz çalışır
                    kalibrasyonu_bitir()
                    ear_taban = float(np.median(ear_ornek)) if ear_ornek else 0.28
                    ham_imlec.clear()
                    durum = "KLAVYE"
        else:
            # ---------------- göz durumu: kapalı mı? (kalibrasyonda ölçülen açık göze göre)
            kapali = ear is not None and ear < 0.55 * ear_taban
            yari_kapali = ear is not None and ear < 0.8 * ear_taban
            if not yari_kapali and bakis is not None:  # göz kapanırken bakış tahmini bozulur → imleci dondur
                if kumanda.mod == "BAKIŞ":
                    v = ozellik_vektoru() if kisisel is not None else None
                    hedef_p = (ridge_tahmin(kisisel, v)[0] if v is not None
                               else np.array([bakis[1], bakis[0], 1.0]) @ W_esleme)
                    if kumanda.ters:
                        hedef_p[0] = G - hedef_p[0]
                else:
                    kumanda.guncelle(bakis, kafa)
                    hedef_p = np.array([G / 2 + kumanda.x * G / 2, (Y + METIN_Y - 40) / 2 + kumanda.y * (Y - METIN_Y - 40) / 2])
                ham_imlec.append(np.clip(hedef_p, [0, METIN_Y], [G - 1, Y - 41]))
                orta = np.median(np.array(ham_imlec), axis=0)            # ani sıçramaları at
                imlec = tuple(np.array(imlec) + 0.15 * (orta - np.array(imlec)))   # yavaş üstel yumuşatma
                # histerezis: vurgulanan kutu, imleç yeni kutuda KUTU_GECIS süre kalınca değişir
                k_simdi = imlecin_kutusu(*imlec)
                if k_simdi == etkin_kutu:
                    aday_kutu = None
                elif k_simdi != aday_kutu:
                    aday_kutu, aday_t = k_simdi, simdi
                elif simdi - aday_t >= KUTU_GECIS:
                    etkin_kutu, aday_kutu = k_simdi, None
                gecmis_kutu.append((simdi, etkin_kutu))
            if kapali:
                if kapali_bas is None:
                    kapali_bas = simdi
                    # gözler kapanmaya başlamadan ~0,2 sn önce bakılan kutu
                    onceki = [k for t, k in gecmis_kutu if t <= simdi - 0.2]
                    secilecek = onceki[-1] if onceki else etkin_kutu
                if not secildi and simdi - kapali_bas >= KAPALI_SURE:
                    sec(secilecek); secildi = True
            else:
                kapali_bas, secildi = None, False
            etkin = secilecek if kapali_bas is not None else etkin_kutu

            # ---------------- kutular
            kutular = secenekler()
            for i in range(kutu_n):
                r = kutu_dikdortgeni(i)
                bos = i >= len(kutular)
                renk = RENK["kutu_ust"] if (i == etkin and not bos) else RENK["kutu"]
                if bos:
                    renk = (22, 26, 38)
                pygame.draw.rect(ekran, renk, r, border_radius=14)
                if test and i == hedef:
                    pygame.draw.rect(ekran, RENK["sari"], r, 6, border_radius=14)
                if bos or test:
                    if test:
                        yaz(str(i + 1), F_DEV, RENK["soluk"], merkez=r.center)
                    continue
                ogeler = kutular[i]
                if ogeler == ["GERİ"]:
                    yaz("← GERİ", F_BUYUK, RENK["sari"], merkez=r.center)
                elif len(ogeler) == 1:
                    yaz(ETIKET.get(ogeler[0], ogeler[0]), F_DEV, RENK["yazi"], merkez=r.center)
                else:
                    satirlar = [ogeler[j:j + 4] for j in range(0, len(ogeler), 4)]
                    for s_i, sat_o in enumerate(satirlar):
                        yaz("  ".join(ETIKET_KISA.get(o, o) for o in sat_o), F_BUYUK,
                            RENK["yazi"], merkez=(r.centerx, r.centery + (s_i - (len(satirlar) - 1) / 2) * 46))
                if i == etkin and kapali_bas is not None:  # göz kapalıyken dolan halka
                    oran = min((simdi - kapali_bas) / KAPALI_SURE, 1)
                    pygame.draw.arc(ekran, RENK["yesil"], r.inflate(-20, -20), 0, 2 * math.pi * oran, 8)
            if not yari_kapali:
                pygame.draw.circle(ekran, RENK["yesil"], (int(imlec[0]), int(imlec[1])), 10, 3)

            # ---------------- üst alan: yazılan metin ya da test skoru
            pygame.draw.rect(ekran, (24, 28, 44), (10, 10, G - KAM_G - 30, METIN_Y - 20), border_radius=12)
            if test:
                dogru, toplam = sonuc_test.get(kutu_n, (0, 0))
                yaz(f"İSABET TESTİ · {kutu_n} kutu: sarı çerçeveli kutuya bak, gözünü kapalı tut", F_ORTA,
                    RENK["sari"], sol_ust=(26, 22))
                ozet = "   ".join(f"{n} kutu: {d}/{t} (%{100 * d / t:.0f})" for n, (d, t) in sorted(sonuc_test.items()) if t)
                yaz(ozet or "henüz deneme yok", F_ORTA, RENK["yazi"], sol_ust=(26, 62))
            else:
                yaz((metin[-46:] if metin else "") + ("|" if int(simdi * 2) % 2 else " "), F_BUYUK,
                    RENK["yazi"], sol_ust=(26, 30))
                adim = "kök" if not yol else f"{len(yol)}. adım"
                yaz(f"{kutu_n} kutu · {adim} · kontrol: {kumanda.mod}" + (" · yön ters" if kumanda.ters else "")
                    + (f" · model: {model_adi} · eşleme: {esleme_turu}, tahmini hata ≈ {kal_hatasi:.0f} px"
                       if kal_hatasi is not None else ""),
                    F_KUCUK, RENK["soluk"], sol_ust=(26, 96))
            if simdi - son_secim_t < 1.0 and son_secim_bilgi:
                yaz(son_secim_bilgi, F_ORTA, RENK["yesil"] if son_secim_bilgi != "YANLIŞ" else RENK["kirmizi"],
                    sol_ust=(G - KAM_G - 260, 96))
            if bakis is None:
                yaz("Yüz bulunamadı — kameraya bak", F_ORTA, RENK["kirmizi"], merkez=(G // 2, METIN_Y + 30))

        yaz("4/6/8/9 ya da +/-: kutu sayısı   t: isabet testi   k: bakış/kafa   x: ters   c: kalibrasyon   m: model   q: çık",
            F_KUCUK, RENK["soluk"], sol_ust=(14, Y - 30))
        if kare_bgr is not None:                        # kamera önizlemesi (ayna)
            kucuk = cv2.resize(cv2.flip(kare_bgr, 1), (KAM_G, KAM_Y))
            ekran.blit(pygame.image.frombuffer(cv2.cvtColor(kucuk, cv2.COLOR_BGR2RGB).tobytes(), (KAM_G, KAM_Y), "RGB"),
                       (G - KAM_G - 10, 12))
            if ear is not None and ear_taban:
                yaz(f"göz açıklığı {ear / ear_taban:4.0%}", F_KUCUK, RENK["soluk"], sol_ust=(G - KAM_G - 10, 12 + KAM_Y + 2))
        pygame.display.flip()

        if os.environ.get("KLAVYE_TEST_KARE"):         # yalnızca otomatik test için
            main.sayac = getattr(main, "sayac", 0) + 1
            if main.sayac in tuple(int(v) for v in os.environ["KLAVYE_TEST_KARE"].split(",")):
                pygame.image.save(ekran, f"/tmp/klavye_{main.sayac}.png")
            if main.sayac >= max(int(v) for v in os.environ["KLAVYE_TEST_KARE"].split(",")):
                print("METIN:", repr(metin), "TEST:", sonuc_test)
                calisiyor = False

    kaynak.kapat()
    pygame.quit()


if __name__ == "__main__":
    main()
