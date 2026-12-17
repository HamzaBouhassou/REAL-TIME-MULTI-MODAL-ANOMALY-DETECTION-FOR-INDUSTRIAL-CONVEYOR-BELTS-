"""
vae_gpc.py : pilier 3 (VAE) version 2. Utilisé par train_vae_gpc.py (Colab) ET plus tard par l'application.

Ce qui change par rapport à app/vae.py :
  1. On ne regarde QUE la bande (la structure métallique à gauche est retirée) et à meilleure résolution (224 x 320).
  2. Le score est LOCAL : la plus forte erreur de reconstruction sur un carré de l'image, pas la moyenne de toute l'image
     (la moyenne diluait les petits objets : séparation 0,62 dans notre mesure).
  3. L'alarme est LISSEE dans le temps : médiane des k derniers scores au-dessus d'un seuil calibré.
  4. Le seuil vient d'une calibration sur de la bande saine et il est enregistré avec le modèle (JSON dans le .pt).
  5. Reconstruction déterministe (moyenne mu, sans tirage aléatoire) pour un score stable.

Architecture : Conv-VAE, 4 convolutions de pas 2, espace latent de 128 dimensions (comme dans la thèse).
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

H, W = 224, 320                 # taille d'entrée du modèle (bande recadrée puis redimensionnée)
LATENT = 128
BELT_X0_FRAC = 235.0 / 1280.0   # bord gauche de la bande dans la vidéo du site (à adapter à une autre caméra)


class ConvVAE(nn.Module):
    def __init__(self, latent: int = LATENT):
        super().__init__()

        def down(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        def up(i, o):
            return nn.Sequential(nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.enc = nn.Sequential(down(3, 32), down(32, 64), down(64, 128), down(128, 256))   # 224x320 -> 14x20
        self.feat = 256 * (H // 16) * (W // 16)
        self.fc_mu = nn.Linear(self.feat, latent)
        self.fc_lv = nn.Linear(self.feat, latent)
        self.fc_dec = nn.Linear(latent, self.feat)
        self.dec = nn.Sequential(up(256, 128), up(128, 64), up(64, 32), nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def encode(self, x):
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_lv(h)

    def decode(self, z):
        return self.dec(self.fc_dec(z).view(-1, 256, H // 16, W // 16))

    def forward(self, x):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        return self.decode(z), mu, lv


def preprocess(frame_bgr: np.ndarray, x0_frac: float = BELT_X0_FRAC) -> np.ndarray:
    """Image BGR (H0,W0,3) -> uint8 (H, W, 3) RGB : bande recadrée puis redimensionnée."""
    w0 = frame_bgr.shape[1]
    crop = frame_bgr[:, int(w0 * x0_frac):]
    return cv2.cvtColor(cv2.resize(crop, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def to_tensor(rgb_u8: np.ndarray, device) -> torch.Tensor:
    """uint8 (N,H,W,3) ou (H,W,3) -> float (N,3,H,W) dans [0,1]."""
    t = torch.from_numpy(rgb_u8)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    return t.permute(0, 3, 1, 2).float().div_(255.0).to(device)


def error_map(model: ConvVAE, x: torch.Tensor) -> torch.Tensor:
    """Erreur quadratique moyenne par pixel (moyenne sur les 3 canaux) : (N, H, W)."""
    with torch.no_grad():
        rec, _, _ = model.eval()(x)
    return ((x - rec) ** 2).mean(1)


def local_score(err: torch.Tensor, patch: int = 16, stride: int = 8) -> torch.Tensor:
    """Plus forte erreur moyenne sur un carré de patch x patch pixels : (N,)."""
    return F.avg_pool2d(err.unsqueeze(1), patch, stride).flatten(1).amax(1)


class TemporalAlarm:
    """Alarme lissée : médiane des k derniers scores > seuil."""

    def __init__(self, thr: float, k: int = 10):
        self.thr, self.k, self.buf = thr, k, []

    def update(self, score: float):
        self.buf.append(float(score))
        self.buf = self.buf[-self.k:]
        smooth = float(np.median(self.buf))
        return smooth > self.thr, smooth


class VaeScorerV2:
    """Charge un fichier .pt écrit par train_vae_gpc.py et note des images."""

    def __init__(self, path: str, device: str = "cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.device = device
        self.model = ConvVAE().to(device)
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.meta = ck["meta"]                      # seuil, k, vidéo d'entraînement, époques, etc.
        self.alarm = TemporalAlarm(self.meta["thr"], self.meta["k"])

    def score(self, frame_bgr: np.ndarray) -> float:
        x = to_tensor(preprocess(frame_bgr, self.meta.get("x0_frac", BELT_X0_FRAC)), self.device)
        return float(local_score(error_map(self.model, x))[0])

    def step(self, frame_bgr: np.ndarray):
        """Renvoie (alarme, score brut, score lissé)."""
        s = self.score(frame_bgr)
        flag, smooth = self.alarm.update(s)
        return flag, s, smooth
