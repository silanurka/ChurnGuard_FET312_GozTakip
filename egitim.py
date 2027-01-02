"""
egitim.py — Model A ve Model B'nin ORTAK eğitim/değerlendirme kodu.
Aynı kayıp, aynı erken durdurma, aynı dönem bütçesi → adil karşılaştırma (ölçütler madde 4).
"""
import copy, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def cihaz_sec():
    c = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", c, "|", torch.cuda.get_device_name(0) if c.type == "cuda" else "GPU yok (yavaş olacak)")
    return c


# ---------------------------------------------------------------- veri (GPU belleğinde)
class GPUVeri:
    """Bir bölmenin tamamını GPU'ya bir kez yükler. Veri küçük (33.000 × 36 × 60 bayt ≈ 71 MB),
    bu yüzden DataLoader'a gerek yok; Windows'ta da sorunsuz ve çok hızlı."""

    def __init__(self, veri, idx, istat, cihaz):
        kafa = (veri["kafa"][idx] - np.array(istat["kafa_ortalama"])) / np.array(istat["kafa_std"])
        self.goruntu = torch.from_numpy(veri["goruntu"][idx]).to(cihaz)               # (N,36,60) uint8
        self.kafa = torch.from_numpy(kafa.astype(np.float32)).to(cihaz)               # (N,2) normalize
        self.bakis = torch.from_numpy(veri["bakis"][idx].astype(np.float32)).to(cihaz)  # (N,3) hedef
        self.n = len(idx)

    def yiginlar(self, yigin_boyutu, karistir=False, uretec=None):
        sira = torch.randperm(self.n, generator=uretec) if karistir else torch.arange(self.n)
        for i in range(0, self.n, yigin_boyutu):
            j = sira[i:i + yigin_boyutu].to(self.goruntu.device)
            yield self.goruntu[j], self.kafa[j], self.bakis[j]


# ---------------------------------------------------------------- veri artırma (yalnızca eğitimde)
def veri_artir(x):
    """x: (B,1,H,W) 0–1 aralığında. Parlaklık/kontrast değişimi + ±2 piksel kaydırma.
    Yatay çevirme YOK: çevirmek bakış yönünü (yaw) değiştirir, etiket bozulur."""
    B = x.shape[0]
    kontrast = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    parlaklik = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.1, 0.1)
    ort = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - ort) * kontrast + ort + parlaklik).clamp(0, 1)
    # kaydırma: affine_grid ile örnek başına rastgele öteleme
    H, W = x.shape[2:]
    teta = torch.zeros(B, 2, 3, device=x.device)
    teta[:, 0, 0] = 1; teta[:, 1, 1] = 1
    teta[:, 0, 2] = torch.empty(B, device=x.device).uniform_(-2, 2) * 2 / W
    teta[:, 1, 2] = torch.empty(B, device=x.device).uniform_(-2, 2) * 2 / H
    izgara = F.affine_grid(teta, x.shape, align_corners=False)
    return F.grid_sample(x, izgara, padding_mode="border", align_corners=False)


# ---------------------------------------------------------------- kayıp
def acisal_kayip(tahmin, gercek):
    """Ortalama açısal hata (derece). Hem kayıp fonksiyonu hem ana ölçüt.
    Tahmin önce birim küreye izdüşürülür (||ĝ|| = 1)."""
    tahmin = F.normalize(tahmin.float(), dim=1)
    cos = (tahmin * gercek).sum(dim=1).clamp(-1 + 1e-7, 1 - 1e-7)   # acos'un gradyanı ±1'de patlar
    return torch.rad2deg(torch.acos(cos)).mean()


def parametre_say(model):
    egitilebilir = sum(p.numel() for p in model.parameters() if p.requires_grad)
    toplam = sum(p.numel() for p in model.parameters())
    return egitilebilir, toplam


# ---------------------------------------------------------------- değerlendirme
@torch.no_grad()
def tahmin_et(model, veriseti, hazirla, yigin_boyutu=512):
    """model.eval() + torch.no_grad() ile tahmin (ölçütler madde 4). Birim vektör döndürür (numpy)."""
    model.eval()
    ciktilar = []
    for x, kafa, _ in veriseti.yiginlar(yigin_boyutu):
        with torch.autocast(device_type=x.device.type, enabled=x.device.type == "cuda"):
            cikti = model(hazirla(x, egitim=False), kafa)
        ciktilar.append(F.normalize(cikti.float(), dim=1).cpu())
    return torch.cat(ciktilar).numpy()


@torch.no_grad()
def kayip_hesapla(model, veriseti, hazirla, yigin_boyutu=512):
    model.eval()
    toplam, n = 0.0, 0
    for x, kafa, y in veriseti.yiginlar(yigin_boyutu):
        with torch.autocast(device_type=x.device.type, enabled=x.device.type == "cuda"):
            cikti = model(hazirla(x, egitim=False), kafa)
        toplam += acisal_kayip(cikti, y).item() * len(y)
        n += len(y)
    return toplam / n


# ---------------------------------------------------------------- eğitim döngüsü
def egit(model, egt, dgr, hazirla, optimizer, max_donem=30, sabir=5, yigin_boyutu=128,
         tohum=0, zamanlayici=None, yazdir=True, degerlendirme_yigin=512):
    """Erken durdurmalı eğitim. En iyi doğrulama hatasındaki ağırlıklar geri yüklenir.
    Döndürür: gecmis = {egitim_kayip, dogrulama_kayip, en_iyi_donem, donem_sayisi, sure_sn}"""
    cihaz = next(model.parameters()).device
    amp = cihaz.type == "cuda"
    olcekleyici = torch.amp.GradScaler("cuda", enabled=amp)   # karışık hassasiyet: 4 GB GPU'da bellek ve hız kazancı
    uretec = torch.Generator().manual_seed(tohum)

    gecmis = {"egitim_kayip": [], "dogrulama_kayip": []}
    en_iyi, en_iyi_agirlik, en_iyi_donem, bekleme = float("inf"), None, 0, 0
    t0 = time.time()
    for donem in range(1, max_donem + 1):
        model.train()
        toplam, n = 0.0, 0
        for x, kafa, y in egt.yiginlar(yigin_boyutu, karistir=True, uretec=uretec):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=cihaz.type, enabled=amp):
                cikti = model(hazirla(x, egitim=True), kafa)
            kayip = acisal_kayip(cikti, y)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(optimizer)
            olcekleyici.update()
            toplam += kayip.item() * len(y); n += len(y)
        if zamanlayici is not None:
            zamanlayici.step()

        egt_kayip = toplam / n
        dgr_kayip = kayip_hesapla(model, dgr, hazirla, degerlendirme_yigin)
        if not np.isfinite(egt_kayip) or not np.isfinite(dgr_kayip):
            # Eğitim patladı (çok yüksek öğrenme oranı vb.) → bu denemeyi durdur
            gecmis["egitim_kayip"].append(float("nan")); gecmis["dogrulama_kayip"].append(float("nan"))
            if yazdir:
                print(f"  dönem {donem:2d} | kayıp NaN/sonsuz oldu → eğitim durduruldu (ayar kararsız)")
            break
        gecmis["egitim_kayip"].append(egt_kayip)
        gecmis["dogrulama_kayip"].append(dgr_kayip)

        iyilesti = dgr_kayip < en_iyi - 1e-4
        if iyilesti:
            en_iyi, en_iyi_donem, bekleme = dgr_kayip, donem, 0
            en_iyi_agirlik = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bekleme += 1
        if yazdir:
            print(f"  dönem {donem:2d} | eğitim {egt_kayip:6.3f}° | doğrulama {dgr_kayip:6.3f}°"
                  f"{'  ★' if iyilesti else ''}")
        if bekleme >= sabir:
            if yazdir:
                print(f"  Erken durdurma: {sabir} dönemdir iyileşme yok.")
            break

    if en_iyi_agirlik is not None:          # hiç iyi dönem yoksa (patlama) mevcut ağırlıklar kalır
        model.load_state_dict(en_iyi_agirlik)
    gecmis.update(en_iyi_donem=en_iyi_donem, en_iyi_dogrulama=en_iyi,
                  donem_sayisi=len(gecmis["egitim_kayip"]), sure_sn=time.time() - t0, patladi=en_iyi_agirlik is None)
    return gecmis
