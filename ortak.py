"""
ortak.py — Tüm not defterlerinin (02_baseline, 03_modelA, 04_modelB, 05_sonuclar) ortak kullandığı fonksiyonlar.
Aynı veri, aynı bölme ve aynı metrikler = adil karşılaştırma (FET312 ölçütleri, madde 4).
"""
import json, random
from pathlib import Path

import numpy as np

ISLENMIS = Path("islenmis")
SONUCLAR = Path("sonuclar")
SEKILLER = Path("sekiller")


# ---------------------------------------------------------------- veri
def veri_yukle(klasor=ISLENMIS):
    """01_veri_hazirlama.ipynb çıktısını okur.
    Döndürür: veri (dict), bolme (dict: egitim/dogrulama/test -> indeks dizisi), istat (dict)."""
    klasor = Path(klasor)
    with np.load(klasor / "mpiigaze_islenmis.npz") as d:
        veri = {k: d[k] for k in d.files}
    with open(klasor / "bolme.json", encoding="utf-8") as f:
        bolme = {k: np.array(v) for k, v in json.load(f)["indeksler"].items()}
    with open(klasor / "istatistikler.json", encoding="utf-8") as f:
        istat = json.load(f)
    return veri, bolme, istat


# ---------------------------------------------------------------- tohum
def tohum_sabitle(tohum):
    """Python, NumPy ve (varsa) PyTorch rastgeleliğini sabitler → yeniden üretilebilirlik."""
    random.seed(tohum)
    np.random.seed(tohum)
    try:
        import torch
        torch.manual_seed(tohum)
        torch.cuda.manual_seed_all(tohum)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# ---------------------------------------------------------------- açılar ve metrikler
def birim(v):
    """Vektörleri birim uzunluğa getirir (||g|| = 1)."""
    v = np.asarray(v, dtype=np.float64)
    return v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-12, None)


def bakis_3d_to_2d(g):
    """(N,3) bakış vektörü -> (N,2) [pitch, yaw] radyan (MPIIGaze ReadMe formülü)."""
    g = birim(g)
    return np.stack([np.arcsin(np.clip(-g[:, 1], -1, 1)), np.arctan2(-g[:, 0], -g[:, 2])], axis=1)


def acisal_hata(tahmin, gercek):
    """Her örnek için iki 3B vektör arasındaki açı (derece)."""
    cos = np.sum(birim(tahmin) * birim(gercek), axis=1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def metrikler(tahmin, gercek):
    """Ana ölçüt: ortalama açısal hata (°). İkincil: pitch/yaw üzerinden MAE ve RMSE (°)."""
    ah = acisal_hata(tahmin, gercek)
    fark = np.degrees(bakis_3d_to_2d(tahmin) - bakis_3d_to_2d(gercek))
    return {
        "acisal_hata": float(ah.mean()),
        "mae": float(np.abs(fark).mean()),
        "rmse": float(np.sqrt((fark ** 2).mean())),
    }


# ---------------------------------------------------------------- sonuç kaydı
def sonuc_kaydet(ad, sozluk):
    """Bir modelin sonuçlarını sonuclar/<ad>.json dosyasına yazar (05_sonuclar tabloyu buradan kurar)."""
    SONUCLAR.mkdir(exist_ok=True)
    with open(SONUCLAR / f"{ad}.json", "w", encoding="utf-8") as f:
        json.dump(sozluk, f, indent=2, ensure_ascii=False)
    print(f"Kaydedildi → {SONUCLAR / (ad + '.json')}")
