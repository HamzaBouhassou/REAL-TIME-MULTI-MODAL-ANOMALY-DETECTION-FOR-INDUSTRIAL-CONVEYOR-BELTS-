"""
wtconv_sd.py : WTConv + perte SD pour YOLO11 (testé par lecture du code d'Ultralytics 8.4.24, PAS encore exécuté).

Ce fichier remplace app/wtconv_sdloss.py et la partie WTConv de app/runner.py.

CE QUI CHANGE PAR RAPPORT A TON ANCIEN CODE
1. Filtre de Haar corrigé : l'ancien filtre HH valait -LL (rang 3), la transformée n'était pas inversible.
   Maintenant HH = [[1,-1],[-1,1]]/2 : base orthonormée, reconstruction parfaite (selftest() le vérifie).
2. WTConv suit la structure de Finder et al. (ECCV 2024) : convolution depthwise k x k sur l'image
   + convolution depthwise sur les 4 sous-bandes de chaque niveau, avec un facteur d'échelle appris.
3. Le bloc est un nn.Module ordinaire (pas un Conv d'Ultralytics) : la fusion Conv+BN d'Ultralytics l'ignore,
   donc plus l'erreur  'WTConvLayer' object has no attribute 'weight'.
4. WTConv est branché AVANT l'entraînement (le modèle apprend avec), jamais "à chaud" sur un best.pt déjà entraîné.
5. La perte SD agit pendant l'entraînement (poids selon la taille de la cible), pas comme re-score à l'inférence.

HONNETETE SUR LA PERTE SD
La forme  L = b_LBS * L_BS + b_LBL * L_BL  vient de Yang et al. (AAAI 2025). Le coefficient d'échelle
b_B ci-dessous (racine de la surface relative de la cible) est MON choix, je n'ai pas vérifié les équations
exactes de l'article. Dans la thèse, décris ce qui est réellement implémenté ici.

IMPORTANT : ce fichier doit rester importable (même dossier que main.py / runner.py) pour recharger
un modèle entraîné avec lui :  import wtconv_sd  AVANT  YOLO("best.pt").
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.block import Bottleneck
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import BboxLoss, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou


# ═══════════════════════════ 1. Transformée de Haar (corrigée) ═══════════════════════════
def haar_filters() -> torch.Tensor:
    """4 filtres 2x2 orthonormés : LL, LH, HL, HH. Forme [4, 1, 2, 2]."""
    ll = torch.tensor([[1., 1.], [1., 1.]]) / 2
    lh = torch.tensor([[1., -1.], [1., -1.]]) / 2    # variation horizontale
    hl = torch.tensor([[1., 1.], [-1., -1.]]) / 2    # variation verticale
    hh = torch.tensor([[1., -1.], [-1., 1.]]) / 2    # diagonale  (CORRIGE : l'ancien code mettait -LL)
    return torch.stack([ll, lh, hl, hh]).unsqueeze(1)


def wavelet_analysis(x: torch.Tensor, filt: torch.Tensor) -> torch.Tensor:
    """[B,C,H,W] -> [B,C,4,H/2,W/2]  (H et W pairs)."""
    b, c, h, w = x.shape
    weight = filt.to(x.dtype).repeat(c, 1, 1, 1)                       # [4C,1,2,2]
    y = F.conv2d(x, weight, stride=2, groups=c)                        # [B,4C,H/2,W/2]
    return y.reshape(b, c, 4, h // 2, w // 2)


def wavelet_synthesis(x: torch.Tensor, filt: torch.Tensor) -> torch.Tensor:
    """[B,C,4,h,w] -> [B,C,2h,2w]  (transformée inverse exacte)."""
    b, c, _, h, w = x.shape
    weight = filt.to(x.dtype).repeat(c, 1, 1, 1)                       # [4C,1,2,2]
    return F.conv_transpose2d(x.reshape(b, c * 4, h, w), weight, stride=2, groups=c)


# ═══════════════════════════ 2. WTConv ═══════════════════════════
class _Scale(nn.Module):
    def __init__(self, shape, init):
        super().__init__()
        self.w = nn.Parameter(torch.full(shape, float(init)))

    def forward(self, x):
        return x * self.w


class WTConv2d(nn.Module):
    """Convolution par ondelettes (Finder et al., ECCV 2024). Entrée et sortie : c canaux, même taille."""

    def __init__(self, c: int, k: int = 3, levels: int = 2):
        super().__init__()
        self.c, self.levels = c, levels
        self.register_buffer("filt", haar_filters(), persistent=False)
        self.base_conv = nn.Conv2d(c, c, k, padding=k // 2, groups=c, bias=False)
        self.base_scale = _Scale((1, c, 1, 1), 1.0)
        self.wt_convs = nn.ModuleList(
            [nn.Conv2d(4 * c, 4 * c, k, padding=k // 2, groups=4 * c, bias=False) for _ in range(levels)])
        self.wt_scales = nn.ModuleList([_Scale((1, 4 * c, 1, 1), 0.1) for _ in range(levels)])

    def forward(self, x):
        ll_levels, h_levels, shapes = [], [], []
        cur = x
        for i in range(self.levels):
            shapes.append(cur.shape)
            ph, pw = cur.shape[2] % 2, cur.shape[3] % 2
            if ph or pw:
                cur = F.pad(cur, (0, pw, 0, ph))
            coef = wavelet_analysis(cur, self.filt)                         # [B,C,4,h,w]
            cur = coef[:, :, 0]                                             # sous-bande LL pour le niveau suivant
            b, c, _, h, w = coef.shape
            t = self.wt_scales[i](self.wt_convs[i](coef.reshape(b, c * 4, h, w))).reshape(b, c, 4, h, w)
            ll_levels.append(t[:, :, 0])
            h_levels.append(t[:, :, 1:4])
        nxt = 0
        for i in reversed(range(self.levels)):
            ll = ll_levels[i] + nxt
            nxt = wavelet_synthesis(torch.cat([ll.unsqueeze(2), h_levels[i]], dim=2), self.filt)
            nxt = nxt[:, :, :shapes[i][2], :shapes[i][3]]                   # retire le remplissage éventuel
        return self.base_scale(self.base_conv(x)) + nxt


class WTConvBlock(nn.Module):
    """Remplace le Conv 3x3 d'un Bottleneck : WTConv + BatchNorm + SiLU (+ 1x1 si les canaux changent)."""

    def __init__(self, c1: int, c2: int, k: int = 3, levels: int = 2):
        super().__init__()
        self.proj = nn.Conv2d(c1, c2, 1, bias=False) if c1 != c2 else nn.Identity()
        self.wt = WTConv2d(c2, k, levels)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.wt(self.proj(x))))


class WTConvAdd(nn.Module):
    """Mode 'residual' : garde le Conv 3x3 pré-entraîné ET ajoute une branche WTConv multipliée par gamma (init 0).
    Au départ le réseau est identique au modèle pré-entraîné ; la branche ondelettes apporte son effet pendant l'entraînement."""

    def __init__(self, orig: nn.Module, c1: int, c2: int, k: int = 3, levels: int = 2):
        super().__init__()
        self.orig = orig
        self.proj = nn.Conv2d(c1, c2, 1, bias=False) if c1 != c2 else nn.Identity()
        self.wt = WTConv2d(c2, k, levels)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()
        self.gamma = nn.Parameter(torch.zeros(1, c2, 1, 1))

    def forward(self, x):
        return self.orig(x) + self.gamma * self.act(self.bn(self.wt(self.proj(x))))


def inject_wtconv(det_model: nn.Module, layers=(6, 8, 13, 16), levels: int = 2, k: int = 3,
                  mode: str = "residual") -> int:
    """Remplace cv1 (Conv 3x3) des Bottleneck des couches indiquées. Renvoie le nombre de blocs remplacés.
    A appeler sur un modèle NEUF (avant l'entraînement)."""
    n = 0
    for idx in layers:
        for mod in det_model.model[idx].modules():
            if isinstance(mod, Bottleneck) and getattr(getattr(mod.cv1, "conv", None), "kernel_size", None) == (3, 3):
                c_in, c_out = mod.cv1.conv.in_channels, mod.cv1.conv.out_channels
                if mode == "replace":      # fidèle à "remplacer le Conv" : démarre avec des poids aléatoires
                    mod.cv1 = WTConvBlock(c_in, c_out, k=k, levels=levels)
                else:                      # "residual" : garde le Conv pré-entraîné, ajoute la branche WTConv
                    mod.cv1 = WTConvAdd(mod.cv1, c_in, c_out, k=k, levels=levels)
                n += 1
    return n


# ═══════════════════════════ 3. Perte SD (poids selon la taille de la cible) ═══════════════════════════
class SDBboxLoss(BboxLoss):
    """Perte de boîte  L_i = b_LBS * (1 - IoU) + b_LBL * (rho^2/c^2 + alpha*v)   avec
         b_B   = delta * clamp( sqrt(surface relative de la cible) / s_ref , 0, 1 )
         b_LBS = 1 - delta + b_B      (similarité : pèse plus pour les GRANDES cibles)
         b_LBL = 1 + delta - b_B      (localisation : pèse plus pour les PETITES cibles)
    Si b_LBS = b_LBL = 1 on retrouve exactement la perte CIoU standard d'Ultralytics. La perte DFL est inchangée."""

    delta = 0.5
    s_ref = 0.5
    normalize = True   # garde le MEME niveau global de perte que la CIoU standard (sinon l'ablation est faussée par un simple changement d'échelle)
    calls = 0     # compteur : prouve que la perte est bien utilisée pendant l'entraînement

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                target_scores_sum, fg_mask, imgsz, stride):
        loss_std, loss_dfl = super().forward(pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                             target_scores_sum, fg_mask, imgsz, stride)   # CIoU standard (référence)
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1).float()
        pb, tb = pred_bboxes[fg_mask].float(), target_bboxes[fg_mask].float()
        iou = bbox_iou(pb, tb, xywh=False, CIoU=False)
        ciou = bbox_iou(pb, tb, xywh=False, CIoU=True)
        # taille réelle (en pixels) de la cible de chaque ancre positive
        st = stride.squeeze(-1).unsqueeze(0).expand_as(fg_mask)[fg_mask].float()                # [M]
        w_px = (tb[:, 2] - tb[:, 0]).clamp(min=1e-3) * st
        h_px = (tb[:, 3] - tb[:, 1]).clamp(min=1e-3) * st
        rel = (w_px * h_px) / (float(imgsz[0]) * float(imgsz[1]))
        b_B = self.delta * (rel.sqrt() / self.s_ref).clamp(0, 1)
        b_lbs = (1 - self.delta + b_B).detach().unsqueeze(-1)
        b_lbl = (1 + self.delta - b_B).detach().unsqueeze(-1)
        l_bs = 1.0 - iou                      # bbox_iou renvoie déjà [M,1] : surtout PAS de unsqueeze (sinon produit M x M)
        l_bl = iou - ciou
        assert (b_lbs * l_bs).shape == weight.shape, (b_lbs.shape, l_bs.shape, weight.shape)
        loss_iou = ((b_lbs * l_bs + b_lbl * l_bl) * weight).sum() / target_scores_sum.float()
        raw = loss_iou.detach()
        if self.normalize:
            loss_iou = loss_iou * (loss_std.detach() / raw.clamp(min=1e-8))
        SDBboxLoss.calls += 1
        if SDBboxLoss.calls <= 3:   # diagnostic des 3 premiers appels
            print(f"[GPC-debug] appel {SDBboxLoss.calls}: perte SD brute={float(raw):.4f} | CIoU standard={float(loss_std.detach()):.4f} | apres normalisation={float(loss_iou.detach()):.4f} | "
                  f"ancres positives={int(fg_mask.sum())} | surface relative moy={float(rel.mean()):.4f} | "
                  f"b_LBS moy={float(b_lbs.mean()):.3f} | b_LBL moy={float(b_lbl.mean()):.3f} | "
                  f"nan={bool(torch.isnan(loss_iou.detach()))}")
        return loss_iou.to(loss_dfl.dtype), loss_dfl


class SDDetectionModel(DetectionModel):
    """DetectionModel qui utilise la perte SD. (On change la classe du modèle : ça survit à deepcopy/EMA.)"""

    def init_criterion(self):
        crit = v8DetectionLoss(self)
        crit.bbox_loss = SDBboxLoss(crit.reg_max).to(crit.device)
        return crit


# ═══════════════════════════ 4. Entraîneur Ultralytics ═══════════════════════════
def make_trainer(use_wtconv: bool, use_sd: bool, layers=(6, 8, 13, 16), levels: int = 2, mode: str = "residual"):
    from ultralytics.models.yolo.detect import DetectionTrainer

    class GPCTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg, weights, verbose)
            if use_wtconv:
                n = inject_wtconv(model, layers=layers, levels=levels, mode=mode)
                print(f"[GPC] WTConv ({mode}) : {n} blocs Bottleneck modifiés (couches {layers})")
                assert n > 0, "aucun bloc remplacé : vérifie les numéros de couches"
            if use_sd:
                model.__class__ = SDDetectionModel
                print("[GPC] Perte SD activée (delta=%.2f, s_ref=%.2f)" % (SDBboxLoss.delta, SDBboxLoss.s_ref))
            return model

    return GPCTrainer


# ═══════════════════════════ 5. Auto-test (à lancer une fois) ═══════════════════════════
def selftest():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 20, 20)
    filt = haar_filters()
    rec = wavelet_synthesis(wavelet_analysis(x, filt), filt)
    err = (rec - x).abs().max().item()
    print(f"reconstruction Haar : erreur max = {err:.2e}  (doit être < 1e-5)")
    assert err < 1e-5
    for size in (20, 25):                                                    # pair et impair
        y = WTConv2d(8, 3, 2)(torch.randn(2, 8, size, size))
        assert y.shape == (2, 8, size, size), y.shape
    print("WTConv2d : formes correctes (tailles paires et impaires)")
    from ultralytics.nn.modules.conv import Conv
    orig = Conv(8, 8, 3, 1).eval()
    add = WTConvAdd(orig, 8, 8, 3, 2).eval()
    xx = torch.randn(1, 8, 16, 16)
    d = (add(xx) - orig(xx)).abs().max().item()
    print(f"branche résiduelle à l'initialisation : écart avec le Conv d'origine = {d:.2e}  (doit être 0)")
    assert d < 1e-6
    print("selftest OK")


if __name__ == "__main__":
    selftest()