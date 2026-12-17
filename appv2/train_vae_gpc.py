"""
train_vae_gpc.py : entraîne le VAE v2 sur la bande SAINE, calibre le seuil, puis (facultatif) l'évalue.

A LANCER SUR COLAB (GPU). Dans le dossier /content/appv2 il faut :
    vae_gpc.py, train_vae_gpc.py
    demo.mp4                      (ta vidéo propre)
    conveyor_anomalies_v5_large.mp4 + frame_labels_v5.csv   (pour l'évaluation, facultatif)

    !python /content/appv2/train_vae_gpc.py --video /content/appv2/demo.mp4 \
        --eval-video /content/appv2/conveyor_anomalies_v5_large.mp4 --eval-labels /content/appv2/frame_labels_v5.csv

Découpage dans le temps de demo.mp4 (le fond des images d'évaluation n'a servi NI à l'entraînement NI au seuil) :
    entraînement : 0 % à 50 % | calibration du seuil : 50 % à 65 % | évaluation : 65 % à 100 %
    (les vidéos d'anomalies v4/v5 viennent de demo.mp4 : l'image i de la vidéo d'anomalies a le fond de l'image i de demo.mp4)
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vae_gpc as V  # noqa: E402


def read_frames(path, a_frac, b_frac):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lo, hi = int(n * a_frac), int(n * b_frac)
    out, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if lo <= i < hi:
            out.append(V.preprocess(fr))
        i += 1
    cap.release()
    return np.stack(out), n


def scores_of(model, rgb, dev, bs=32):
    res = []
    for i in range(0, len(rgb), bs):
        x = V.to_tensor(rgb[i:i + bs], dev)
        res.append(V.local_score(V.error_map(model, x)).cpu())
    return torch.cat(res).numpy()


def rolling_median(s, k):
    return np.array([np.median(s[max(0, i - k + 1):i + 1]) for i in range(len(s))])


def auc(scores, y):
    s, y = np.asarray(scores, float), np.asarray(y, int)
    r = np.empty(len(s))
    r[s.argsort()] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="/content/drive/MyDrive/gpc_runs/vae")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=1e-3, help="poids du terme KL (petit = meilleure reconstruction)")
    ap.add_argument("--k", type=int, default=10, help="lissage : médiane des k derniers scores")
    ap.add_argument("--margin", type=float, default=1.10, help="seuil = marge x plus grand score lissé sain")
    ap.add_argument("--eval-video", default="")
    ap.add_argument("--eval-labels", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    print("appareil :", dev)

    tr, n_frames = read_frames(a.video, 0.0, 0.50)
    va, _ = read_frames(a.video, 0.50, 0.65)
    print(f"vidéo : {n_frames} images | entraînement : {len(tr)} | calibration : {len(va)}")

    model = V.ConvVAE().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    data = torch.from_numpy(tr)                       # uint8 (N,H,W,3) en mémoire
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(data))
        tot = rec_tot = 0.0
        for i in range(0, len(data), a.batch):
            x = V.to_tensor(data[perm[i:i + a.batch]].numpy(), dev)
            x = (x * torch.empty(len(x), 1, 1, 1, device=dev).uniform_(0.9, 1.1) + 0.01 * torch.randn_like(x)).clamp(0, 1)
            rec, mu, lv = model(x)
            rec_loss = F.mse_loss(rec, x, reduction="sum") / len(x)
            kl = -0.5 * torch.sum(1 + lv - mu.pow(2) - lv.exp()) / len(x)
            loss = rec_loss + a.beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            rec_tot += rec_loss.item() * len(x)
        sched.step()
        if ep == 1 or ep % 10 == 0 or ep == a.epochs:
            print(f"époque {ep:3d}/{a.epochs} | perte {tot / len(data):9.2f} | reconstruction {rec_tot / len(data):9.2f} | {time.time() - t0:5.0f} s", flush=True)

    # --- calibration du seuil sur des images saines jamais vues à l'entraînement ---
    s_val = scores_of(model, va, dev)
    sm_val = rolling_median(s_val, a.k)
    thr = float(sm_val.max() * a.margin)
    print(f"\ncalibration : score brut moyen {s_val.mean():.5f} (écart-type {s_val.std():.5f}) | "
          f"max lissé {sm_val.max():.5f} | SEUIL = {thr:.5f}")

    meta = {"thr": thr, "k": a.k, "x0_frac": V.BELT_X0_FRAC, "train_video": os.path.basename(a.video),
            "train_frames": int(len(tr)), "epochs": a.epochs, "beta": a.beta, "latent": V.LATENT,
            "input": [V.H, V.W], "patch": 16, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    path = os.path.join(a.out, "vae_gpc.pt")
    torch.save({"state": model.state_dict(), "meta": meta}, path)
    json.dump(meta, open(os.path.join(a.out, "vae_gpc_calibration.json"), "w"), indent=2)
    print("modèle enregistré :", path)

    # --- évaluation sur la vidéo d'anomalies, uniquement après la zone d'entraînement ---
    if a.eval_video and a.eval_labels:
        lab = list(csv.DictReader(open(a.eval_labels, encoding="utf-8")))
        rgb, _ = read_frames(a.eval_video, 0.0, 1.0)
        start = int(n_frames * 0.65)                 # même instant que la fin de la calibration (n_frames = images de demo.mp4)
        s = scores_of(model, rgb, dev)
        sm = rolling_median(s, a.k)
        y = np.array([1 if lab[i]["label"] == "bad" else 0 for i in range(len(rgb))])
        idx = np.arange(start, len(rgb))
        print(f"\n=== EVALUATION sur les images {start} à {len(rgb) - 1} de la vidéo d'anomalies (jamais vues) ===")
        print(f"séparation (AUC)  score brut : {auc(s[idx], y[idx]):.3f} | score lissé : {auc(sm[idx], y[idx]):.3f}")
        flag = sm > thr
        g, b = idx[y[idx] == 0], idx[y[idx] == 1]
        print(f"fausses alertes sur {len(g)} images saines : {flag[g].mean():.1%}")
        print(f"détection sur {len(b)} images anormales    : {flag[b].mean():.1%}")
        # délai au début de chaque période anormale contenue dans la zone évaluée
        i, k = start, 0
        while i < len(rgb):
            if y[i] == 1 and (i == 0 or y[i - 1] == 0):
                j = i
                while j < len(rgb) and y[j] == 1:
                    j += 1
                first = next((m for m in range(i, j) if flag[m]), None)
                k += 1
                msg = "jamais alertée" if first is None else f"alerte après {first - i} images ({(first - i) / 25:.2f} s)"
                print(f"période anormale {k} (images {i}-{j - 1}) : {msg}")
                i = j
            else:
                i += 1
        with open(os.path.join(a.out, "vae_eval.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "label", "score", "score_lisse", "alarme"])
            for m in range(len(rgb)):
                w.writerow([m, lab[m]["label"], f"{s[m]:.6f}", f"{sm[m]:.6f}", int(flag[m])])
        print("détail enregistré :", os.path.join(a.out, "vae_eval.csv"))


if __name__ == "__main__":
    main()
