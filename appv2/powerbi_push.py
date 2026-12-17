"""
powerbi_push.py : envoie les résultats d'une session DIRECTEMENT dans Power BI (service en ligne), sans fichier CSV à envoyer.

Principe : dans Power BI on crée UNE FOIS un « jeu de données de diffusion en continu » (streaming dataset, option API) ;
Power BI donne une « URL de push ». Quand tu cliques sur Arrêter, le serveur envoie les lignes de la session à cette URL.
Le rapport Power BI construit sur ce jeu de données voit alors la nouvelle session après une actualisation de la page.

Les colonnes ci-dessous doivent être créées EXACTEMENT avec ces noms et ces types dans Power BI (voir GUIDE_POWERBI_PUSH.md).
Limites de Power BI : environ 120 requêtes par minute et par jeu de données ; on envoie donc par paquets de 500 lignes, avec une pause.
"""
import datetime as dt
import math
import time

import requests

SCHEMA = [("session_id", "Texte"), ("ts", "Date et heure"), ("t_s", "Nombre"), ("level", "Texte"), ("level_rank", "Nombre"),
          ("vae_smooth", "Nombre"), ("vae_thr", "Nombre"), ("vae_ratio", "Nombre"), ("flow_mt", "Nombre"), ("jam", "Nombre"),
          ("yolo_alert", "Nombre"), ("yolo_max_conf", "Nombre"), ("yolo_classes", "Texte"), ("ms_total", "Nombre")]


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def to_rows(frames, started_at, max_rows=6000):
    """Images d'une session (dictionnaires du SessionRecorder) -> lignes JSON plates pour Power BI."""
    t0 = dt.datetime.strptime(started_at, "%Y-%m-%d %H:%M:%S")
    step = max(1, math.ceil(len(frames) / max_rows))
    rows = []
    for r in frames[::step]:
        rows.append({"session_id": str(r["session_id"]),
                     "ts": (t0 + dt.timedelta(seconds=_num(r["t_s"]))).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                     "t_s": _num(r["t_s"]), "level": str(r["level"]), "level_rank": _num(r["level_rank"]),
                     "vae_smooth": _num(r["vae_smooth"]), "vae_thr": _num(r["vae_thr"]), "vae_ratio": _num(r["vae_ratio"]),
                     "flow_mt": _num(r["flow_mt"]), "jam": _num(r["jam"]), "yolo_alert": _num(r["yolo_alert"]),
                     "yolo_max_conf": _num(r["yolo_max_conf"]), "yolo_classes": str(r["yolo_classes"]), "ms_total": _num(r["ms_total"])})
    return rows


def push(push_url, rows, batch=500, pause=0.8, timeout=25):
    """Envoie les lignes par paquets. Renvoie {'sent','total','errors'} ; s'arrête au premier refus."""
    sent, errors = 0, []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        try:
            r = requests.post(push_url, json=chunk, timeout=timeout)
        except requests.RequestException as e:
            errors.append(f"pas de réponse de Power BI ({type(e).__name__})")
            break
        if r.status_code == 200:
            sent += len(chunk)
        else:
            hint = {400: "les colonnes ou leurs types ne correspondent pas au jeu de données (voir GUIDE_POWERBI_PUSH.md)",
                    401: "l'URL de push est refusée (clé invalide ou jeu de données supprimé)",
                    404: "l'URL de push n'existe pas : recopie-la en entier depuis Power BI",
                    429: "trop de requêtes : attends une minute"}.get(r.status_code, "")
            errors.append(f"HTTP {r.status_code} {hint} | {r.text[:160]}")
            break
        time.sleep(pause)
    return {"sent": sent, "total": len(rows), "errors": errors}
