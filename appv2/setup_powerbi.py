"""
setup_powerbi.py : enregistre l'URL de push Power BI dans config_gpc.json et envoie UNE ligne de test (session_id = TEST).

Depuis le dossier appv2, venv activé :
    python setup_powerbi.py
Il demande l'URL de push (elle contient une clé : elle reste invisible à l'écran). Ne la colle jamais dans une conversation.
"""
import getpass
import json
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from notifier_gpc import DEFAULT, _merge  # noqa: E402
from powerbi_push import push, to_rows  # noqa: E402

CFG = "config_gpc.json"


def main():
    url = getpass.getpass("URL de push Power BI (commence par https://api.powerbi.com/, invisible pendant la saisie) : ").strip()
    if not url.startswith("https://api.powerbi.com/"):
        print("\n[ECHEC] Cette URL ne commence pas par https://api.powerbi.com/ . Recopie la « Push URL » donnée par Power BI après la création du jeu de données.")
        return
    test = to_rows([{"session_id": "TEST", "t_s": 0, "level": "NORMAL", "level_rank": 0, "vae_smooth": 0.002, "vae_thr": 0.004,
                     "vae_ratio": 0.5, "flow_mt": 1.0, "jam": 0, "yolo_alert": 0, "yolo_max_conf": 0.9, "yolo_classes": "tapis",
                     "ms_total": 78.0}], time.strftime("%Y-%m-%d %H:%M:%S"))
    res = push(url, test)
    if res["errors"]:
        print("\n[ECHEC] Power BI a refusé la ligne de test :", res["errors"][0])
        print("L'URL n'est PAS enregistrée. Corrige le problème, puis relance.")
        return
    print("[OK] Power BI a accepté la ligne de test (session_id = TEST : ne la sélectionne pas dans ton rapport).")
    cfg = _merge(DEFAULT, {})
    if os.path.exists(CFG):
        try:
            cfg = _merge(DEFAULT, json.load(open(CFG, encoding="utf-8-sig")))
        except json.JSONDecodeError:
            print("(config_gpc.json illisible : lance d'abord  python fill_config_from_old.py)")
    if os.path.exists(CFG) and os.path.getsize(CFG) > 0:
        shutil.copy(CFG, CFG + ".bak")
    cfg["powerbi"] = {"enabled": True, "push_url": url}
    json.dump(cfg, open(CFG + ".tmp", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    os.replace(CFG + ".tmp", CFG)
    print(f"[OK] {CFG} mis à jour : à chaque « Arrêter », la session est envoyée dans Power BI.")


if __name__ == "__main__":
    main()
