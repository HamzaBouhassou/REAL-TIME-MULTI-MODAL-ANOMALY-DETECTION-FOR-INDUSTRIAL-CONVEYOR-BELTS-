"""
setup_sms.py : configure le canal SMS (ClickSend) dans config_gpc.json, SUR TON ORDINATEUR.
Tes identifiants sont tapés ici, dans le terminal (la clé API n'apparaît pas à l'écran) : ne les écris nulle part ailleurs.

Depuis le dossier appv2, venv activé :
    python setup_sms.py
    python setup_sms.py --number 0608304470        (numéro marocain à 10 chiffres, ou +212608304470)

Il fait, dans l'ordre :
  1. vérifie le format du numéro (international, ex. +212608304470) ;
  2. demande l'identifiant et la clé API de ton compte ClickSend (page « Developers > API credentials ») ;
  3. vérifie auprès de ClickSend que ces identifiants sont acceptés et affiche le solde ;
  4. écrit tout dans config_gpc.json (copie de sécurité : config_gpc.json.bak) et active le canal SMS ;
  5. propose d'envoyer UN SMS de test.
"""
import argparse
import getpass
import json
import os
import re
import shutil
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from notifier_gpc import DEFAULT, _merge  # noqa: E402

CFG = "config_gpc.json"


def normalize_ma(raw):
    """Numéro marocain -> format international +212XXXXXXXXX. Renvoie (numéro, None) ou (None, explication)."""
    n = re.sub(r"[\s.\-()]", "", raw or "")
    if n.startswith("00"):
        n = "+" + n[2:]
    if n.startswith("+212"):
        rest = n[4:]
    elif n.startswith("0"):
        rest = n[1:]
        if len(rest) != 9:
            return None, (f"« {raw} » a {len(n)} chiffres. Un numéro marocain en a 10 (06 ou 07 suivi de 8 chiffres, "
                          f"par exemple 06 12 34 56 78). Il manque probablement un chiffre : vérifie-le sur ton téléphone.")
    elif n.startswith("+"):
        return n, None                                           # autre pays : on garde tel quel
    else:
        rest = n
    if not re.fullmatch(r"[5-8]\d{8}", rest):
        return None, f"« {raw} » n'est pas un numéro marocain valide (attendu : +212 puis 9 chiffres commençant par 5, 6, 7 ou 8)."
    return "+212" + rest, None


def setup_twilio(num):
    sid = input("Account SID Twilio (commence par AC…, sur la page d'accueil de la console) : ").strip()
    tok = getpass.getpass("Auth Token Twilio (invisible pendant la saisie) : ").strip()
    frm = input("Ton numéro Twilio (celui qui ENVOIE, ex. +12025550123) : ").strip().replace(" ", "")
    cfg = _merge(DEFAULT, {})
    if os.path.exists(CFG):
        try:
            cfg = _merge(DEFAULT, json.load(open(CFG, encoding="utf-8-sig")))
        except json.JSONDecodeError:
            print("(config_gpc.json illisible : lance d'abord  python fill_config_from_old.py  pour le réparer)")
    s = cfg["sms"]
    r = requests.get(f"{s['twilio_base']}/2010-04-01/Accounts/{sid}.json", auth=(sid, tok), timeout=20)
    if r.status_code != 200:
        print(f"\n[ECHEC] Twilio refuse ces identifiants (code {r.status_code}). Recopie l'Account SID et l'Auth Token depuis la console Twilio (page d'accueil).")
        return
    print("[OK] Identifiants acceptés.")
    if os.path.exists(CFG) and os.path.getsize(CFG) > 0:
        shutil.copy(CFG, CFG + ".bak")
    s.update(enabled=True, provider="twilio", account_sid=sid, auth_token=tok, from_number=frm, to=[num])
    json.dump(cfg, open(CFG + ".tmp", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    os.replace(CFG + ".tmp", CFG)
    print(f"[OK] {CFG} mis à jour : SMS Twilio vers {num[:4]}*****{num[-2:]}.\nTeste avec :  python test_notifications.py --sms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--number", default="")
    ap.add_argument("--provider", default="clicksend", choices=["clicksend", "twilio"], help="fournisseur SMS")
    a = ap.parse_args()

    num, err = normalize_ma(a.number or input("Numéro qui recevra les SMS (ex. 0612345678 ou +212612345678) : ").strip())
    if err:
        print("\n[ECHEC]", err)
        return
    print(f"Numéro retenu : {num[:4]}*****{num[-2:]}")

    if a.provider == "twilio":
        return setup_twilio(num)
    user = input("Identifiant (username) ClickSend : ").strip()
    key = getpass.getpass("Clé API ClickSend (invisible pendant la saisie) : ").strip()
    if not user or not key:
        print("\n[ECHEC] Identifiant ou clé vide. Ils se trouvent dans ClickSend : menu « Developers » > « API credentials ».")
        return

    cfg = _merge(DEFAULT, {})
    if os.path.exists(CFG):
        try:
            cfg = _merge(DEFAULT, json.load(open(CFG, encoding="utf-8-sig")))
        except json.JSONDecodeError:
            print("(config_gpc.json illisible : lance d'abord  python fill_config_from_old.py  pour le réparer ; je repars d'un modèle vierge)")
    s = cfg["sms"]
    r = requests.get(s["api_url"].split("/v3/")[0] + "/v3/account", auth=(user, key), timeout=20)
    if r.status_code != 200:
        print(f"\n[ECHEC] ClickSend refuse ces identifiants (code {r.status_code}).")
        print("        -> Utilise l'identifiant et la clé de « Developers > API credentials », pas ton mot de passe de connexion.")
        print("        -> Ton nouveau compte doit aussi avoir confirmé son adresse e-mail et son numéro de téléphone.")
        return
    d = r.json().get("data", {})
    print(f"[OK] Identifiants acceptés. Solde du compte : {d.get('balance')} {d.get('_currency', {}).get('currency_name_short', '')}")

    if os.path.exists(CFG) and os.path.getsize(CFG) > 0:
        shutil.copy(CFG, CFG + ".bak")
    s.update(enabled=True, provider="clicksend", username=user, api_key=key, to=[num])
    json.dump(cfg, open(CFG + ".tmp", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    os.replace(CFG + ".tmp", CFG)
    print(f"[OK] {CFG} mis à jour : SMS activé vers {num[:4]}*****{num[-2:]}.")

    if input("\nEnvoyer UN SMS de test maintenant (coût : quelques centimes) ? [o/N] ").strip().lower() in ("o", "oui", "y"):
        body = {"messages": [{"source": "gpc", "from": s["sender"], "body": "Test GPC " + time.strftime("%H:%M"), "to": num}]}
        r = requests.post(s["api_url"], json=body, auth=(user, key), timeout=20)
        if r.status_code != 200:
            print(f"[ECHEC] ClickSend répond {r.status_code} : {r.text[:160]}")
            return
        for m in r.json().get("data", {}).get("messages", []):
            ok = m.get("status") == "SUCCESS"
            print("[OK]" if ok else "[ECHEC]", "SMS vers", num[:4] + "*****" + num[-2:], ":", m.get("status"))
            if not ok:
                print("   -> Un compte d'essai ne peut souvent écrire qu'au numéro vérifié à l'inscription. Vérifie aussi que le pays (Maroc) est autorisé,")
                print("      et essaie de mettre  \"sender\": \"\"  ou le numéro dédié ClickSend dans la section sms de config_gpc.json.")
        print("Regarde ton téléphone ; ensuite :  python test_notifications.py")
    else:
        print("\nPour tester plus tard :  python test_notifications.py --sms")


if __name__ == "__main__":
    main()