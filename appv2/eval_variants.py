"""
eval_variants.py : mesure les modèles entraînés (base, wt, sd, both) sur TROIS jeux de test :
    1. test       : le test normal (objets de tailles variées)            -> déjà proche de 0,995 : saturé
    2. test_hard  : objets 10 fois plus petits et moins contrastés        -> là où WTConv / SD doivent aider
    3. reel       : tes images réelles (dossier conveyor), jamais vues    -> test de généralisation (facultatif)
et écrit  eval_variants.csv  dans le dossier des résultats.

A LANCER SUR COLAB, après les entraînements :
    !python /content/appv2/eval_variants.py --root /content/appv2/dataset_site
    # avec les images réelles (voir les instructions envoyées avec ce fichier) :
    !python /content/appv2/eval_variants.py --root /content/appv2/dataset_site --real /content/conveyor/data_real.yaml
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wtconv_sd  # noqa: E402,F401  (nécessaire pour recharger les modèles WTConv / SD)
import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402


def fix_path(yaml_path, root):
    """Le data_*.yaml écrit sous Windows contient un chemin Windows : on le remplace par celui de Colab."""
    d = yaml.safe_load(open(yaml_path, encoding='utf-8'))
    d['path'] = root
    yaml.safe_dump(d, open(yaml_path, 'w', encoding='utf-8'))


def score(model, data, split, imgsz=640):
    r = model.val(data=data, split=split, imgsz=imgsz, plots=False, verbose=False)
    return {"P": round(float(r.box.mp), 4), "R": round(float(r.box.mr), 4),
            "mAP50": round(float(r.box.map50), 4), "mAP50-95": round(float(r.box.map), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/appv2/dataset_site")
    ap.add_argument("--project", default="/content/drive/MyDrive/gpc_runs")
    ap.add_argument("--variants", default="base,wt,sd,both")
    ap.add_argument("--real", default="", help="data_real.yaml des images réelles (facultatif)")
    ap.add_argument("--imgsz", type=int, default=640, help="taille d'image à l'inférence (640 = taille d'entraînement)")
    a = ap.parse_args()

    sets = [("test", os.path.join(a.root, "data.yaml"), "test")]
    hard = os.path.join(a.root, "data_hard.yaml")
    if os.path.exists(hard):
        fix_path(hard, a.root)
        sets.append(("test_hard", hard, "val"))
    else:
        print("data_hard.yaml absent : lance d'abord  make_dataset.py --only-hard")
    if a.real:
        fix_path(a.real, os.path.dirname(os.path.abspath(a.real)))
        sets.append(("reel", a.real, "val"))

    rows = []
    for v in a.variants.split(","):
        best = os.path.join(a.project, v, "weights", "best.pt")
        if not os.path.exists(best):
            print(f"[{v}] introuvable : {best}")
            continue
        model = YOLO(best)
        for name, data, split in sets:
            try:
                s = score(model, data, split, a.imgsz)
            except Exception as e:                       # un jeu qui plante ne doit pas arrêter les autres
                print(f"[{v}/{name}] erreur : {e}")
                continue
            row = {"variante": v, "jeu": name, **s}
            rows.append(row)
            print(row, flush=True)

    out = os.path.join(a.project, f"eval_variants_{a.imgsz}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["variante", "jeu", "P", "R", "mAP50", "mAP50-95"])
        w.writeheader()
        w.writerows(rows)
    print("\nTableau écrit :", out)
    print(f"\n  variante   " + "   ".join(f"{n:>10s}" for n, _, _ in sets) + f"    (mAP50, taille {a.imgsz})")
    for v in a.variants.split(","):
        vals = [next((r["mAP50"] for r in rows if r["variante"] == v and r["jeu"] == n), None) for n, _, _ in sets]
        print(f"  {v:9s}  " + "   ".join(f"{x if x is not None else '-':>10}" for x in vals))


if __name__ == "__main__":
    main()
