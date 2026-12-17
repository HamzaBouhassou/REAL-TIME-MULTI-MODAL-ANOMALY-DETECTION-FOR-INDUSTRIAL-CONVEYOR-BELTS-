"""Pour chaque type d'anomalie : quel niveau le systeme a donne (KNOWN_DEFECT = type reconnu, POTENTIAL_ANOMALY = 'objet inconnu')
et quelle classe YOLO a ete proposee. Usage :
  python analyze_tears.py --frames results\\demo_motion_stall\\frames.csv --labels ..\\frame_labels_demo.csv"""
import argparse, csv, collections
ap = argparse.ArgumentParser()
ap.add_argument("--frames", required=True)
ap.add_argument("--labels", required=True)
a = ap.parse_args()
rows = list(csv.DictReader(open(a.frames, encoding="utf-8")))
lab = list(csv.DictReader(open(a.labels, encoding="utf-8")))
n = min(len(rows), len(lab))
print("colonnes de frames.csv :", list(rows[0].keys()))
for cls in ["dechirure", "matiere_off", "matiere_on", "corps_etranger"]:
    idx = [i for i in range(n) if lab[i]["label"] == "bad" and cls in [c for c in lab[i]["classes"].split("|") if c]]
    if not idx:
        continue
    lv = collections.Counter(rows[i]["level"] for i in idx)
    seen = collections.Counter()
    for i in idx:
        for c in set(c for c in rows[i].get("yolo_classes", "").split("|") if c):
            seen[c] += 1
    print(f"\n{cls} : {len(idx)} images")
    print("  niveau du systeme :", {k: f"{100 * v / len(idx):.0f}%" for k, v in lv.most_common()})
    print("  classes proposees par YOLO sur ces images :", {k: f"{100 * v / len(idx):.0f}%" for k, v in seen.most_common()})
