"""
make_dataset.py : fabrique un jeu de données YOLO à 4 classes à partir de TA vidéo propre (demo.mp4).

Classes (les 4 premières dans le même ordre que ton classes.txt) :
    0 dechirure       déchirure de la bande
    1 matiere_off     matière tombée / déversée (anomalie)
    2 matiere_on      matière transportée sur la bande (normal)
    3 tapis           la bande elle-même (normal)
    4 corps_etranger  barre métallique posée sur la bande (anomalie)
Le VAE (pilier 3) reste chargé des objets INCONNUS : pour le tester honnêtement, on lui présentera
plus tard des objets d'un type que YOLO n'a jamais vu.

Séparation SANS fuite : on découpe la vidéo dans le temps.
    train : 0 % à 65 % de la vidéo | val : 65 % à 82 % | test : 82 % à 100 %
Aucune image de val ou de test ne vient de la zone d'entraînement.

Utilisation (depuis thesis_system, venv activé) :
    python make_dataset.py static_files\\demo.mp4 --out dataset_site
Essai rapide :  --n-train 40 --n-val 10 --n-test 10

LIMITE A DIRE DANS LA THESE : un seul site, une seule caméra, anomalies SIMULEES.
"""
import argparse
import os
import random

import cv2
import numpy as np

CLASSES = ["dechirure", "matiere_off", "matiere_on", "tapis", "corps_etranger"]
XL = 235  # bord gauche de la bande (structure métallique à gauche dans cette vidéo)


def noise(rng, h, w, s=1.0, sig=1.0):
    n = rng.normal(0, 1, (h, w)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), s)
    return n / (n.std() + 1e-6) * sig


def lightmap(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.clip(0.85 - 0.35 * ((xx / w) + (yy / h) - 1), 0.55, 1.2)


def blob(rng, S, cx, cy, rx, ry, k=10, j=0.18):
    t = np.linspace(0, 2 * np.pi, k, endpoint=False)
    r = 1 + rng.uniform(-j, j, k)
    pts = np.stack([cx + np.cos(t) * rx * r, cy + np.sin(t) * ry * r], 1).astype(np.int32)
    m = np.zeros(S, np.float32)
    cv2.fillPoly(m, [pts], 1, cv2.LINE_AA)
    return m


# ---------------- sprites : (image BGR, alpha, ombre optionnelle) ----------------
def sprite_bar(rng, L=170, T=9):
    h, w = T * 6, L + 30
    a = np.zeros((h, w), np.float32)
    cv2.line(a, (15, h // 2), (L + 15, h // 2), 1, T, cv2.LINE_AA)
    y = (np.arange(h)[:, None] - h / 2).astype(np.float32)
    shade = np.sqrt(np.clip(1 - (y / (T / 2)) ** 2, 0, 1))
    tex = noise(rng, h, w, 1.0, 0.22) + noise(rng, h, w, 5, 0.18)
    base = np.array([66, 78, 92], np.float32)
    img = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        img[..., c] = base[c] * (0.5 + 0.7 * shade) * (1 + tex)
    ribs = (np.sin(np.arange(w) * 0.8) > 0.55).astype(np.float32)[None, :, None]
    img *= (1 - 0.22 * ribs)
    return np.clip(img, 0, 255), a, None


def sprite_rocks(rng):
    S = (150, 210)
    img = np.zeros((*S, 3), np.float32)
    a = np.zeros(S, np.float32)
    sh = np.zeros(S, np.float32)
    spots = [(60, 75, 34, 22), (105, 90, 26, 19), (150, 80, 22, 16), (85, 110, 20, 14),
             (130, 115, 18, 13), (45, 100, 16, 12), (170, 105, 14, 10), (100, 60, 16, 11)]
    for cx, cy, rx, ry in sorted(spots, key=lambda s: s[1]):
        m = blob(rng, S, cx, cy, rx, ry)
        s2 = cv2.GaussianBlur(np.roll(np.roll(m, 5, 0), 6, 1), (0, 0), 3)
        sh = np.maximum(sh, s2)
        g = rng.uniform(62, 98)
        tex = noise(rng, *S, 1.2, 0.10) + noise(rng, *S, 4, 0.12)
        col = np.stack([g * 0.97, g, g * 1.03], -1) * lightmap(*S)[..., None] * (1 + tex[..., None])
        edge = cv2.GaussianBlur(m, (0, 0), 2.0)
        col = col * (1 - 0.25 * (1 - edge)[..., None] * m[..., None])
        img = img * (1 - m[..., None]) + col * m[..., None]
        a = np.maximum(a, m)
    return np.clip(img, 0, 255), a, sh


def sprite_tear(rng, L=300):
    h, w = 70, L + 30
    inner = np.zeros((h, w), np.float32)
    top, bot = [], []
    for x in range(0, L, 5):
        env = np.sin(x / L * np.pi) ** 0.7
        wid = (1.2 + 5.5 * env) * rng.uniform(0.75, 1.25)
        off = np.sin(x / 55.0) * 2.0 + rng.normal(0, 0.5)
        top.append((15 + x, h / 2 - wid + off))
        bot.append((15 + x, h / 2 + wid + off))
    cv2.fillPoly(inner, [np.array(top + bot[::-1], np.int32)], 1, cv2.LINE_AA)
    halo = cv2.dilate(inner, np.ones((9, 5)))
    lips = np.clip(cv2.GaussianBlur(halo, (0, 0), 2.4) - cv2.GaussianBlur(inner, (0, 0), 1.0), 0, 1)
    fib = ((noise(rng, h, w, 0.9, 1) > 1.9) * lips).astype(np.float32) * 0.5
    img = np.full((h, w, 3), 42, np.float32) + np.stack([lips] * 3, -1) * 44 + fib[..., None] * 35
    a = np.clip(cv2.GaussianBlur(inner, (0, 0), 0.9) * 0.85 + lips * 0.5 + fib * 0.3, 0, 1)
    return np.clip(img, 0, 255), a, None


def sprite_spill(rng):
    S = (120, 260)
    img = np.zeros((*S, 3), np.float32)
    a = np.zeros(S, np.float32)
    for i in range(140):
        d = abs(rng.normal(0, 1))
        x = 60 + d * 55 + rng.normal(0, 6)
        y = 60 + rng.normal(0, 15) * (1 + x / 260)
        r = rng.uniform(1.2, 3.8) if i > 8 else rng.uniform(5, 8)
        m = np.zeros(S, np.float32)
        cv2.circle(m, (int(x), int(y)), max(1, int(r)), 1, -1, cv2.LINE_AA)
        g = rng.uniform(118, 150)
        img = img * (1 - m[..., None]) + np.array([g * 0.97, g, g * 1.02], np.float32) * m[..., None]
        a = np.maximum(a, m * rng.uniform(0.55, 0.95))
    a = np.maximum(a, cv2.GaussianBlur(a, (0, 0), 9) * 0.5)
    img *= (1 + noise(rng, *S, 1.0, 0.08)[..., None])
    return np.clip(img, 0, 255), a, None


MAKERS = {"dechirure": sprite_tear, "matiere_off": sprite_spill, "matiere_on": sprite_rocks, "bar": sprite_bar}
SIZE = {"dechirure": (0.7, 2.0), "matiere_off": (0.6, 1.8), "matiere_on": (0.6, 1.8), "bar": (0.8, 2.2)}


def rotate(sp, ang, scale):
    img, a, sh = sp
    h, w = a.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, scale)
    cs, sn = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sn + w * cs), int(h * cs + w * sn)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    out = [cv2.warpAffine(img, M, (nw, nh)), cv2.warpAffine(a, M, (nw, nh))]
    out.append(cv2.warpAffine(sh, M, (nw, nh)) if sh is not None else None)
    return out


def paste(frame, sp, cx, cy, rng, alpha=1.0, min_px=25):
    """Colle un sprite dans frame (modifié sur place). Renvoie la boîte (x1,y1,x2,y2) ou None."""
    H, W = frame.shape[:2]
    img, a, sh = sp
    h, w = a.shape
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    xa, ya, xb, yb = max(XL, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xb - xa < 12 or yb - ya < 6:
        return None
    sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
    spi, spa = img[sl].copy(), a[sl].copy()
    bg = frame[ya:yb, xa:xb]
    bgm = bg.mean((0, 1))
    spi = spi * np.clip(bgm.mean() / 118.0, 0.75, 1.2)
    spi = 0.72 * spi + 0.28 * bgm
    k = np.zeros((1, 7), np.float32)
    k[0, :] = 1 / 7 if rng.random() < 0.5 else 0
    if k.sum() == 0:
        k[0, 3] = 1
    spi = cv2.filter2D(spi, -1, k)
    spa = cv2.filter2D(spa, -1, k)
    spi = cv2.GaussianBlur(spi, (0, 0), 0.9)
    spa = cv2.GaussianBlur(spa, (0, 0), 0.6)
    spi += noise(rng, *spa.shape, 0.6, 1.8)[..., None]
    spa = spa * alpha
    if sh is None:
        s = np.roll(np.roll(cv2.GaussianBlur(spa, (0, 0), 3), 3, 0), 3, 1)
        bg = bg * (1 - 0.22 * s[..., None])
    else:
        bg = bg * (1 - 0.30 * sh[sl][..., None])
    frame[ya:yb, xa:xb] = bg * (1 - spa[..., None]) + spi * spa[..., None]
    ys, xs = np.where(spa > 0.3 * alpha)
    if len(xs) < min_px:
        return None
    return xs.min() + xa, ys.min() + ya, xs.max() + xa, ys.max() + ya


def yolo_line(cls, box, W, H):
    x1, y1, x2, y2 = box
    return f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"


def make_sample(frame, rng, py_rng, hard=False):
    f = frame.astype(np.float32)
    H, W = f.shape[:2]
    labels = [yolo_line(3, (XL, 0, W - 1, H - 1), W, H)]   # tapis : la bande
    n = py_rng.choice([0, 1, 1, 2, 2, 3])                   # nombre d'anomalies
    kinds = [py_rng.choice(["dechirure", "matiere_off", "matiere_on"]) for _ in range(n)]
    if py_rng.random() < 0.30:
        kinds.append("bar")                                  # corps étranger (classe 4)
    placed = []
    for kind in kinds:
        sp = MAKERS[kind](rng)
        lo, hi = SIZE[kind]
        ang = py_rng.uniform(-20, 20) if kind != "dechirure" else py_rng.uniform(-8, 8)
        r = rotate(sp, ang, py_rng.uniform(0.25, 0.55) if hard else py_rng.uniform(lo, hi))
        for _ in range(8):
            cx, cy = py_rng.uniform(XL + 80, W - 60), py_rng.uniform(70, H - 70)
            if all(abs(cx - px) > 140 or abs(cy - py) > 90 for px, py in placed):
                break
        placed.append((cx, cy))
        box = paste(f, r, cx, cy, rng, alpha=(py_rng.uniform(0.55, 0.9) if hard else 1.0), min_px=(8 if hard else 25))
        if box is not None:
            cls = 4 if kind == "bar" else CLASSES.index(kind)
            labels.append(yolo_line(cls, box, W, H))
    # variations légères de lumière
    f = f * py_rng.uniform(0.92, 1.08) + py_rng.uniform(-6, 6)
    return np.clip(f, 0, 255).astype(np.uint8), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", default="dataset_site")
    ap.add_argument("--n-train", type=int, default=1200)
    ap.add_argument("--n-val", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-hard", action="store_true",
                    help="écrit SEULEMENT le jeu test_hard (objets petits et peu contrastés) dans un dossier existant")
    ap.add_argument("--n-hard", type=int, default=200)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{N} images dans la vidéo - lecture en cours (1 à 3 minutes sur un PC lent)...", flush=True)
    seg = {"train": (0, int(N * 0.65)), "val": (int(N * 0.65), int(N * 0.82)), "test": (int(N * 0.82), N)}
    counts = {"train": a.n_train, "val": a.n_val, "test": a.n_test}
    if a.only_hard:       # graine différente ; train/val/test existants ne sont PAS modifiés
        seg = {"test_hard": seg["test"]}
        counts = {"test_hard": a.n_hard}
        a.seed += 1000
    rng = np.random.default_rng(a.seed)
    py_rng = random.Random(a.seed)

    # on ne garde en mémoire qu'un échantillon d'images par partie (évite de saturer la RAM)
    pool = {}
    wanted = {}
    for split, (s0, s1) in seg.items():
        idx = sorted(set(py_rng.randrange(s0, s1) for _ in range(min(120, s1 - s0))))
        wanted[split] = idx
    need = {i for v in wanted.values() for i in v}
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in need:
            pool[i] = fr
        i += 1
    cap.release()

    for split, (s0, s1) in seg.items():
        os.makedirs(os.path.join(a.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(a.out, "labels", split), exist_ok=True)
        for i in range(counts[split]):
            fr = pool[py_rng.choice(wanted[split])]
            img, labels = make_sample(fr, rng, py_rng, hard=(split == "test_hard"))
            name = f"{split}_{i:05d}"
            cv2.imwrite(os.path.join(a.out, "images", split, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            open(os.path.join(a.out, "labels", split, name + ".txt"), "w").write("\n".join(labels) + "\n")
            if (i + 1) % 50 == 0:
                print(f"  {split} : {i + 1}/{counts[split]}", flush=True)
        print(f"{split} : {counts[split]} images (vidéo, images {s0} à {s1 - 1})")

    if a.only_hard:
        with open(os.path.join(a.out, "data_hard.yaml"), "w", encoding="utf-8") as f:
            f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/test_hard\ntest: images/test_hard\n")
            f.write(f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
        print("data_hard.yaml écrit")
        return
    with open(os.path.join(a.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write(f"nc: {len(CLASSES)}\nnames: {CLASSES}\n")
    print("data.yaml écrit :", os.path.join(a.out, "data.yaml"))


if __name__ == "__main__":
    main()
