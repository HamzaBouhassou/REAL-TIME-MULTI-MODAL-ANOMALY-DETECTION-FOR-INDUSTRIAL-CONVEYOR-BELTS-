"""
train_wtconv_sd.py : entraîne YOLO11s en 4 variantes, DANS LES MEMES CONDITIONS (mêmes données, même graine) :
    base  : YOLO11s tel quel
    wt    : + WTConv
    sd    : + perte SD
    both  : + WTConv + perte SD
puis mesure chacune sur le jeu de TEST (images jamais vues) et écrit ablation.csv.

A LANCER SUR GOOGLE COLAB (GPU T4). Dans une cellule :

    !pip -q install ultralytics
    from google.colab import drive; drive.mount('/content/drive')
    !unzip -q /content/drive/MyDrive/dataset_site.zip -d /content
    !cp /content/drive/MyDrive/wtconv_sd.py /content/drive/MyDrive/train_wtconv_sd.py /content/
    !python /content/wtconv_sd.py                              # auto-test (doit afficher: selftest OK)
    !python /content/train_wtconv_sd.py --variant both --smoke # essai de 1 époque (quelques minutes)
    !python /content/train_wtconv_sd.py --variant all          # les 4 entraînements

Les résultats vont dans  /content/drive/MyDrive/gpc_runs/  (ils survivent à la fin de la session).
"""
import argparse
import csv
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtconv_sd  # noqa: E402
from ultralytics import YOLO  # noqa: E402

VARIANTS = {"base": (False, False), "wt": (True, False), "sd": (False, True), "both": (True, True)}


def fix_yaml(path, root):
    d = yaml.safe_load(open(path, encoding="utf-8"))
    d["path"] = root
    yaml.safe_dump(d, open(path, "w", encoding="utf-8"))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="all", choices=list(VARIANTS) + ["all"])
    ap.add_argument("--root", default="/content/dataset_site")
    ap.add_argument("--project", default="/content/drive/MyDrive/gpc_runs")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="essai rapide : 1 époque sur 10 %% des images")
    a = ap.parse_args()

    data = os.path.join(a.root, "data.yaml")
    d = fix_yaml(data, a.root)
    print("classes :", d["names"])

    names = list(VARIANTS) if a.variant == "all" else [a.variant]
    rows = []
    for v in names:
        use_wt, use_sd = VARIANTS[v]
        print(f"\n===== VARIANTE {v}  (WTConv={use_wt}, SD={use_sd}) =====")
        wtconv_sd.SDBboxLoss.calls = 0
        model = YOLO("yolo11s.pt")
        kw = dict(data=data, epochs=1 if a.smoke else a.epochs, imgsz=640, batch=16, seed=a.seed,
                  deterministic=True, project=a.project, name=("smoke_" if a.smoke else "") + v,
                  exist_ok=True, patience=30, plots=True)
        if a.smoke:
            kw["fraction"] = 0.1
        model.train(trainer=wtconv_sd.make_trainer(use_wt, use_sd), **kw)
        if use_sd:
            print(f"[GPC] la perte SD a été appelée {wtconv_sd.SDBboxLoss.calls} fois")
            assert wtconv_sd.SDBboxLoss.calls > 0, "la perte SD n'a jamais été utilisée !"
        best = os.path.join(a.project, kw["name"], "weights", "best.pt")
        res = YOLO(best).val(data=data, split="test", imgsz=640, plots=False)
        row = {"variante": v, "wtconv": use_wt, "sd": use_sd,
               "P": round(float(res.box.mp), 4), "R": round(float(res.box.mr), 4),
               "mAP50": round(float(res.box.map50), 4), "mAP50-95": round(float(res.box.map), 4)}
        for i, n in enumerate(res.names.values()):
            row["AP50_" + n] = round(float(res.box.ap50[i]), 4) if i < len(res.box.ap50) else ""
        rows.append(row)
        print(row)

    out = os.path.join(a.project, "ablation_smoke.csv" if a.smoke else "ablation.csv")
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("variante", "wtconv", "sd", "P", "R", "mAP50", "mAP50-95"), k))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("\nTableau d'ablation écrit :", out)


if __name__ == "__main__":
    main()
