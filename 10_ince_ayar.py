"""
10_ince_ayar.py — B3 modeline kişisel veriyle ince ayar (kişiye özel uyarlama)
FET312 · ChurnGuard

ÇALIŞTIRMA:  INCE_AYAR.bat   ya da   python 10_ince_ayar.py
Girdi : kisisel_veri/oturum_*.npz (09_veri_topla.py) + islenmis/ (MPIIGaze) + modeller/modelB_B3_tohum0.pt
Çıktı : modeller/modelB_B3_kisisel.pt   (06 demo ve 08 klavye varsa bunu otomatik kullanır)
        sonuclar/kisisel_ince_ayar.json · sekiller/10_kisisel_ince_ayar.png

YÖNTEM (adım adım):
  1. Kişisel veri NOKTAYA göre bölünür: 7×5 ızgaradaki noktaların ~1/3'ü (i+j mod 3 = 1) yalnızca testte kullanılır.
     Aynı noktanın kareleri birbirine çok benzediği için kare bazında rastgele bölmek hatayı olduğundan iyi gösterirdi.
     Sağ alt bölgede de test noktaları var: (4,3) ve (6,4).
  2. Başlangıç: MPIIGaze üzerinde eğitilmiş B3 (tohum 0). Katmana göre azalan öğrenme oranı, B3 ile aynı.
  3. Unutmayı önlemek için her yığının yarısı kişisel veri, yarısı MPIIGaze eğitim kümesinden rastgele örnek.
  4. BatchNorm istatistikleri dondurulur (eval): kişisel veri küçük ve tek kişiden, ortalamaları bozmasın.
  5. Erken durdurma kişisel test noktalarıyla DEĞİL, eğitim noktalarından ayrılan bir doğrulama noktasıyla yapılır
     (i+j mod 3 = 2 olan noktaların yarısı) → test noktaları seçimde hiç kullanılmaz.
  6. Ölçüm: önce/sonra açısal hata — kişisel test noktaları (tümü + sağ alt bölge) ve MPIIGaze testi (p13–p14,
     unutma kontrolü).
  7. Son model, bulunan dönem sayısıyla TÜM kişisel veriyle yeniden eğitilir ve kaydedilir.
  8. Birden çok kişinin verisi varsa (09'da --kisi) sonuçlar kişi bazında da verilir. --yeni_kisi ile ek deney:
     her kişi sırayla tümüyle dışarıda bırakılır → hiç görülmemiş bir yüze genelleme ölçülür.
"""
import argparse, importlib, json, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

KLASOR = Path(__file__).resolve().parent
sys.path.insert(0, str(KLASOR))
demo = importlib.import_module("06_canli_demo")
from ortak import veri_yukle, tohum_sabitle
from egitim import veri_artir, acisal_kayip

IZGARA_SUTUN = 7
# Gözlüklü kişilerin kodları (grafikte ayrı renkte gösterilir). Yeni gözlüklü kişi eklenince buraya yazılır.
GOZLUKLU = {"K5", "K12"}
# Yanlış kodla kaydedilmiş oturumlar: dosya adı → doğru kişi kodu (dosyanın adını değiştirmeye gerek kalmaz)
KOD_DUZELT = {"oturum_k12_20261223_220009.npz": "K13",    # k12 olarak kaydedilmiş, aslında yeni kişi
              "oturum_k15_20261224_133706.npz": "K16"}    # k15 olarak kaydedilmiş, aslında yeni kişi
# Eğitim ve testten çıkarılan kişiler (hatalı kayıt şüphesi). Dosya silinmez, sadece kullanılmaz.
CIKARILAN = {"K23"}
MAX_DONEM, SABIR, YIGIN = 15, 4, 32            # YIGIN: kişisel örnek sayısı / yığın (+ aynı kadar MPIIGaze)


def kisisel_yukle():
    dosyalar = sorted((KLASOR / "kisisel_veri").glob("oturum_*.npz"))
    if not dosyalar:
        raise SystemExit("kisisel_veri/ klasöründe veri yok. Önce VERI_TOPLA.bat ile veri topla.")
    parcalar, eski_no = [], 0
    for o_no, d in enumerate(dosyalar):
        with np.load(d) as z:
            # kişi kodu: dosya adından (oturum_<kişi>_<tarih>_<saat>.npz; adı elle değiştirmek yeterli),
            # yoksa dosyanın içinden. İlk sürümle kaydedilmiş, kodsuz her oturum AYRI bir kişi sayılır:
            # saat sırasıyla K1, K2, ... (bu kayıtlar her biri farklı bir kişiden alındı).
            parca = d.stem.split("_")
            if len(parca) > 3:
                kisi = "_".join(parca[1:-2])
            elif "kisi" in z.files:
                kisi = str(z["kisi"])
            else:
                eski_no += 1
                kisi = f"K{eski_no}"
            kisi = KOD_DUZELT.get(d.name, kisi).upper()     # k1 ile K1 aynı kişi
            if kisi in CIKARILAN:
                print(f"  {d.name}: {kisi} çıkarıldı (CIKARILAN listesinde)")
                continue
            parcalar.append({k: z[k] for k in ["goruntu", "bakis", "kafa", "taraf", "nokta", "hedef_px"]}
                            | {"oturum": np.full(len(z["bakis"]), o_no), "kisi": np.full(len(z["bakis"]), kisi)})
    veri = {k: np.concatenate([p[k] for p in parcalar]) for k in parcalar[0]}
    kisiler, sayilar = np.unique(veri["kisi"], return_counts=True)
    print(f"Kişisel veri: {len(dosyalar)} oturum, {len(veri['bakis'])} göz örneği · kişiler: "
          + ", ".join(f"{k} ({n})" for k, n in zip(kisiler, sayilar)))
    return veri


def nokta_bolmesi(nokta):
    i, j = nokta % IZGARA_SUTUN, nokta // IZGARA_SUTUN
    r = (i + j) % 3
    test = r == 1
    dogrulama = (r == 2) & (j % 2 == 0)        # r == 2 noktalarının yaklaşık yarısı
    return ~test & ~dogrulama, dogrulama, test


class Paket:
    """Bir veri parçasını GPU'ya taşır (görüntü uint8, kafa normalize, bakış)."""

    def __init__(self, goruntu, kafa, bakis, istat, cihaz):
        k = (kafa - np.array(istat["kafa_ortalama"])) / np.array(istat["kafa_std"])
        self.x = torch.from_numpy(np.ascontiguousarray(goruntu)).to(cihaz)
        self.k = torch.from_numpy(k.astype(np.float32)).to(cihaz)
        self.y = torch.from_numpy(bakis.astype(np.float32)).to(cihaz)
        self.n = len(bakis)


def hazirla(x_uint8, istat, cihaz, egitim):
    x = x_uint8.float().unsqueeze(1) / 255.0
    if egitim:
        x = veri_artir(x)                       # parlaklık/kontrast + ±2 px kaydırma (çevirme yok)
    x = F.interpolate(x, size=(144, 240), mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
    ort = torch.tensor(istat["imagenet_ortalama"], device=cihaz).view(1, 3, 1, 1)
    std = torch.tensor(istat["imagenet_std"], device=cihaz).view(1, 3, 1, 1)
    return (x - ort) / std


@torch.no_grad()
def tahmin(model, p, istat, cihaz, yigin=256):
    model.eval()
    cikti = []
    for i in range(0, p.n, yigin):
        with torch.autocast(device_type=cihaz.type, enabled=cihaz.type == "cuda"):
            cikti.append(F.normalize(model(hazirla(p.x[i:i + yigin], istat, cihaz, False), p.k[i:i + yigin]).float(), dim=1))
    return torch.cat(cikti)


def hata_derece(model, p, istat, cihaz, maske=None):
    t = tahmin(model, p, istat, cihaz)
    e = torch.rad2deg(torch.acos((t * p.y).sum(1).clamp(-1 + 1e-7, 1 - 1e-7))).cpu().numpy()
    return float(e.mean() if maske is None else e[maske].mean())


def model_kur(cihaz):
    model = demo.ResNetBakis()
    model.load_state_dict(torch.load(KLASOR / "modeller" / "modelB_B3_tohum0.pt", map_location=cihaz))
    model.to(cihaz)
    o = model.omurga
    opt = torch.optim.AdamW([
        dict(params=[*o[0].parameters(), *o[1].parameters(), *o[4].parameters()], lr=1e-5),
        dict(params=[*o[5].parameters(), *o[6].parameters()], lr=3e-5),
        dict(params=[*o[7].parameters(), *model.bas.parameters()], lr=1e-4)], weight_decay=1e-4)
    return model, opt


def bn_dondur(model):
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


def bir_donem(model, opt, olcek, kis, mpii, istat, cihaz, uretec):
    bn_dondur(model)
    sira = torch.randperm(kis.n, generator=uretec)
    toplam, n = 0.0, 0
    for i in range(0, kis.n, YIGIN):
        a = sira[i:i + YIGIN].to(cihaz)
        b = torch.randint(0, mpii.n, (len(a),), generator=uretec).to(cihaz)
        x = torch.cat([kis.x[a], mpii.x[b]]); k = torch.cat([kis.k[a], mpii.k[b]]); y = torch.cat([kis.y[a], mpii.y[b]])
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=cihaz.type, enabled=cihaz.type == "cuda"):
            cikti = model(hazirla(x, istat, cihaz, True), k)
        kayip = acisal_kayip(cikti, y)
        olcek.scale(kayip).backward(); olcek.step(opt); olcek.update()
        toplam += kayip.item() * len(y); n += len(y)
    return toplam / n


def ince_ayar(k_egt, k_dgr, mpii_egt, istat, cihaz, yazdir=True):
    """B3'ten başlayıp erken durdurmalı ince ayar. Döndürür: model (en iyi ağırlıklar), en iyi dönem, geçmiş."""
    tohum_sabitle(0)
    model, opt = model_kur(cihaz)
    olcek = torch.amp.GradScaler("cuda", enabled=cihaz.type == "cuda")
    uretec = torch.Generator().manual_seed(0)
    en_iyi = hata_derece(model, k_dgr, istat, cihaz)
    gecmis = {"egitim": [None], "dogrulama": [en_iyi]}
    en_iyi_agirlik, en_iyi_donem, bekleme = None, 0, 0
    for donem in range(1, MAX_DONEM + 1):
        e = bir_donem(model, opt, olcek, k_egt, mpii_egt, istat, cihaz, uretec)
        d = hata_derece(model, k_dgr, istat, cihaz)
        gecmis["egitim"].append(e); gecmis["dogrulama"].append(d)
        if yazdir:
            print(f"  dönem {donem:2d}: eğitim kaybı {e:.2f}° · doğrulama {d:.2f}°")
        if d < en_iyi - 0.01:
            en_iyi, en_iyi_donem, bekleme = d, donem, 0
            en_iyi_agirlik = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bekleme += 1
            if bekleme >= SABIR:
                break
    if en_iyi_agirlik is not None:
        model.load_state_dict(en_iyi_agirlik)
    return model, en_iyi_donem, gecmis


def olc(model, k_test, kisi_test, sag_alt, mpii_test, istat, cihaz):
    """Kişisel test (tümü, sağ alt, kişi bazında) + MPIIGaze testi."""
    t = tahmin(model, k_test, istat, cihaz)
    e = torch.rad2deg(torch.acos((t * k_test.y).sum(1).clamp(-1 + 1e-7, 1 - 1e-7))).cpu().numpy()
    return dict(kisisel_test=float(e.mean()), kisisel_sag_alt=float(e[sag_alt].mean()),
                kisi_bazinda={k: float(e[kisi_test == k].mean()) for k in np.unique(kisi_test)},
                mpiigaze_test=hata_derece(model, mpii_test, istat, cihaz))


def yazdir_sonuc(baslik, r):
    print(f"{baslik}: kişisel test {r['kisisel_test']:.2f}° · sağ alt {r['kisisel_sag_alt']:.2f}° · "
          f"MPIIGaze test {r['mpiigaze_test']:.2f}°")
    if len(r["kisi_bazinda"]) > 1:
        print("       kişi bazında: " + " · ".join(f"{k} {v:.2f}°" for k, v in r["kisi_bazinda"].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yeni_kisi", action="store_true",
                    help="ek deney: her kişi sırayla dışarıda bırakılır, diğerlerinin verisiyle ince ayar yapılıp "
                         "o kişide ölçülür (hiç görülmemiş yüze genelleme). Kişi sayısı kadar ek eğitim yapar.")
    ap.add_argument("--sadece_sekil", action="store_true", help="eğitim yapmadan, kayıtlı sonuçlardan şekli yeniden çiz")
    arg = ap.parse_args()
    if arg.sadece_sekil:
        sekil_ciz(); return
    tohum_sabitle(0)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Cihaz:", cihaz)
    kv = kisisel_yukle()
    veri, bolme, istat = veri_yukle(KLASOR / "islenmis")
    mpii_egt = Paket(veri["goruntu"][bolme["egitim"]], veri["kafa"][bolme["egitim"]], veri["bakis"][bolme["egitim"]], istat, cihaz)
    mpii_test = Paket(veri["goruntu"][bolme["test"]], veri["kafa"][bolme["test"]], veri["bakis"][bolme["test"]], istat, cihaz)
    sec = lambda m: Paket(kv["goruntu"][m], kv["kafa"][m], kv["bakis"][m], istat, cihaz)
    sag_alt_tum = (kv["hedef_px"][:, 0] > 0.6) & (kv["hedef_px"][:, 1] > 0.6)

    # ---- 1) ana deney: noktaya göre bölme (tüm kişiler eğitimde var, test noktaları hiç görülmedi)
    egt_m, dgr_m, test_m = nokta_bolmesi(kv["nokta"])
    k_egt, k_dgr, k_test = sec(egt_m), sec(dgr_m), sec(test_m)
    print(f"Bölme (göz örneği): eğitim {k_egt.n} · doğrulama {k_dgr.n} · test {k_test.n} "
          f"(sağ alt {(sag_alt_tum & test_m).sum()})")
    model0, _ = model_kur(cihaz)
    once = olc(model0, k_test, kv["kisi"][test_m], sag_alt_tum[test_m], mpii_test, istat, cihaz)
    yazdir_sonuc("ÖNCE ", once)
    t0 = time.time()
    model, en_iyi_donem, gecmis = ince_ayar(k_egt, k_dgr, mpii_egt, istat, cihaz)
    sonra = olc(model, k_test, kv["kisi"][test_m], sag_alt_tum[test_m], mpii_test, istat, cihaz)
    yazdir_sonuc("SONRA", sonra)
    print(f"       (en iyi dönem {en_iyi_donem}, {time.time() - t0:.0f} sn)")

    # ---- 2) ek deney: yeni kişi (kişi dışarıda bırakma)
    yeni_kisi = {}
    kisiler = np.unique(kv["kisi"])
    if arg.yeni_kisi and len(kisiler) < 2:
        print("Yeni kişi testi için en az 2 kişinin verisi gerekli.")
    elif arg.yeni_kisi:
        # Kişi sayısı azsa kişi kişi (leave-one-subject-out), çoksa kişi bazlı K katlı çapraz doğrulama:
        # kişiler K gruba ayrılır, her turda bir grup TÜMÜYLE dışarıda bırakılır → gruptaki her kişi hiç görülmemiş.
        kat = len(kisiler) if len(kisiler) <= 8 else 5
        sirali = list(kisiler); random.Random(0).shuffle(sirali)
        gruplar = [sirali[i::kat] for i in range(kat)]
        print(f"\nYENİ KİŞİ TESTİ ({'her kişi ayrı' if kat == len(kisiler) else f'kişi bazlı {kat} katlı çapraz doğrulama'}): "
              "dışarıdaki kişiler hiç görülmeden, diğerleriyle ince ayar, onların test noktalarında ölçüm")
        for g_no, grup in enumerate(gruplar, 1):
            disari = np.isin(kv["kisi"], grup)
            mdl, d_, _ = ince_ayar(sec(~disari & egt_m), sec(~disari & dgr_m), mpii_egt, istat, cihaz, yazdir=False)
            for k in sorted(grup):
                p = sec((kv["kisi"] == k) & test_m)
                yeni_kisi[k] = dict(once=hata_derece(model0, p, istat, cihaz), sonra=hata_derece(mdl, p, istat, cihaz),
                                    en_iyi_donem=d_, kat=g_no)
                print(f"  {k}: B3 {yeni_kisi[k]['once']:.2f}° → diğer kişilerle ince ayar {yeni_kisi[k]['sonra']:.2f}°  "
                      f"(kendi verisi dahilken: {sonra['kisi_bazinda'][k]:.2f}°)  [kat {g_no}/{kat}]")
            del mdl
            torch.cuda.empty_cache() if cihaz.type == "cuda" else None
        o = np.mean([v["once"] for v in yeni_kisi.values()]); s_ = np.mean([v["sonra"] for v in yeni_kisi.values()])
        iyi = sum(v["sonra"] < v["once"] for v in yeni_kisi.values())
        print(f"  ORTALAMA: B3 {o:.2f}° → {s_:.2f}° · {iyi}/{len(yeni_kisi)} kişide iyileşme")

    # ---- 3) son model: tüm kişisel veriyle, bulunan dönem sayısı kadar
    if en_iyi_donem == 0:
        print("İnce ayar doğrulamada iyileşme sağlamadı → kişisel model kaydedilmedi (orijinal B3 kullanılmaya devam eder).")
    else:
        tohum_sabitle(0)
        model, opt = model_kur(cihaz)
        olcek = torch.amp.GradScaler("cuda", enabled=cihaz.type == "cuda")
        uretec = torch.Generator().manual_seed(0)
        k_tum = sec(np.ones(len(kv["bakis"]), bool))
        for donem in range(en_iyi_donem):
            bir_donem(model, opt, olcek, k_tum, mpii_egt, istat, cihaz, uretec)
        torch.save(model.state_dict(), KLASOR / "modeller" / "modelB_B3_kisisel.pt")
        print("Kaydedildi: modeller/modelB_B3_kisisel.pt  → 06 demo ve 08 klavye bunu otomatik kullanacak.")

    (KLASOR / "sonuclar").mkdir(exist_ok=True)
    with open(KLASOR / "sonuclar" / "kisisel_ince_ayar.json", "w", encoding="utf-8") as f:
        json.dump(dict(once=once, sonra=sonra, en_iyi_donem=en_iyi_donem, gecmis=gecmis, yeni_kisi=yeni_kisi,
                       kisiler={k: int((kv["kisi"] == k).sum()) for k in kisiler},
                       ornek=dict(egitim=k_egt.n, dogrulama=k_dgr.n, test=k_test.n,
                                  sag_alt_test=int((sag_alt_tum & test_m).sum()))),
                  f, ensure_ascii=False, indent=2)
    sekil_ciz()





def sekil_ciz():
    """sonuclar/kisisel_ince_ayar.json → sekiller/10_kisisel_ince_ayar.png (eğitim gerekmez: --sadece_sekil)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception as e:
        print("Şekil çizilemedi:", e); return
    with open(KLASOR / "sonuclar" / "kisisel_ince_ayar.json", encoding="utf-8") as f:
        r = json.load(f)
    once, sonra, gecmis, yk = r["once"], r["sonra"], r["gecmis"], r.get("yeni_kisi") or {}
    gri, mavi, turuncu = "#9aa5b1", "#2f6fdf", "#e07b39"
    fig, eks = plt.subplots(1, 3 if yk else 2, figsize=(16 if yk else 11, 4.6),
                            gridspec_kw={"width_ratios": [1, 1.6, 1] if yk else [1, 1]})
    # (a) önce / sonra
    ax = eks[0]
    anahtar = ["kisisel_test", "kisisel_sag_alt", "mpiigaze_test"]
    xs = np.arange(3)
    for kaydir, kaynak, renk, etiket in [(-0.18, once, gri, "B3 (öncesi)"), (0.18, sonra, mavi, "B3 + ince ayar")]:
        ax.bar(xs + kaydir, [kaynak[k] for k in anahtar], 0.36, color=renk, label=etiket)
        for x, k in zip(xs, anahtar):
            ax.text(x + kaydir, kaynak[k] + 0.1, f"{kaynak[k]:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xs, ["Kişisel test\n(tümü)", "Kişisel test\n(sağ alt)", "MPIIGaze test\n(unutma kontrolü)"])
    ax.set_ylim(0, max(once[k] for k in anahtar) * 1.35)
    ax.set_ylabel("Ortalama açısal hata (°)"); ax.legend(loc="upper center", ncol=2, fontsize=9)
    ax.set_title("(a) Önce / sonra (test noktaları)")
    # (b) yeni kişi testi
    if yk:
        ax = eks[1]
        kisiler = sorted(yk, key=lambda k: (k.rstrip("0123456789"), int("".join(c for c in k if c.isdigit()) or 0)))
        xs = np.arange(len(kisiler))
        ax.bar(xs - 0.2, [yk[k]["once"] for k in kisiler], 0.4, color=gri)
        ax.bar(xs + 0.2, [yk[k]["sonra"] for k in kisiler], 0.4,
               color=[turuncu if k in GOZLUKLU else mavi for k in kisiler])
        ort_o = np.mean([yk[k]["once"] for k in kisiler]); ort_s = np.mean([yk[k]["sonra"] for k in kisiler])
        ax.axhline(ort_o, color=gri, ls="--", lw=1); ax.axhline(ort_s, color=mavi, ls="--", lw=1)
        ax.set_xticks(xs, kisiler, rotation=60 if len(kisiler) > 14 else 0, fontsize=8 if len(kisiler) > 14 else 10)
        ax.set_ylabel("Açısal hata (°)")
        ax.set_ylim(0, max(max(v["once"], v["sonra"]) for v in yk.values()) * 1.3)
        ax.legend(handles=[Patch(color=gri, label=f"B3 (ort. {ort_o:.2f}°)"),
                           Patch(color=mavi, label=f"diğer kişilerle ince ayar (ort. {ort_s:.2f}°)"),
                           Patch(color=turuncu, label="… gözlüklü kişi")], loc="upper center", ncol=3, fontsize=8.5)
        iyi = sum(yk[k]["sonra"] < yk[k]["once"] for k in kisiler)
        ax.set_title(f"(b) Yeni kişi testi: kişi tümüyle dışarıda ({iyi}/{len(kisiler)} kişide iyileşme)")
    # (c) öğrenme eğrisi
    ax = eks[-1]
    ax.plot(range(len(gecmis["dogrulama"])), gecmis["dogrulama"], "o-", color=mavi, label="kişisel doğrulama")
    ax.plot(range(1, len(gecmis["egitim"])), gecmis["egitim"][1:], "s--", color=turuncu, label="eğitim")
    ax.axvline(r["en_iyi_donem"], color="gray", ls=":", label=f"en iyi dönem ({r['en_iyi_donem']})")
    ax.set_xlabel("Dönem"); ax.set_ylabel("Açısal hata (°)"); ax.legend(fontsize=9)
    ax.set_title(f"({'c' if yk else 'b'}) Öğrenme eğrisi")
    fig.tight_layout()
    (KLASOR / "sekiller").mkdir(exist_ok=True)
    fig.savefig(KLASOR / "sekiller" / "10_kisisel_ince_ayar.png", dpi=150)
    print("Şekil: sekiller/10_kisisel_ince_ayar.png")


if __name__ == "__main__":
    main()
