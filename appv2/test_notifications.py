"""
test_notifications.py : teste CHAQUE canal d'alerte, l'un après l'autre, et dit EXACTEMENT ce qui ne va pas.

Depuis le dossier appv2, venv activé :
    python test_notifications.py                 -> teste Telegram et e-mail
    python test_notifications.py --sms           -> teste aussi le SMS (UN vrai SMS est envoyé : il coûte quelques centimes)
    python test_notifications.py --config autre.json

Il lit  config_gpc.json  (jamais d'identifiants dans le code). Ne colle JAMAIS ce fichier dans une conversation.
"""
import argparse
import json
import os
import smtplib
import sys
import time
from email.message import EmailMessage

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from notifier_gpc import Notifier  # noqa: E402

OK, KO, NA = "  [OK]  ", "  [ECHEC]", "  [--]  "


def telegram(c):
    if not c["enabled"]:
        return print(NA, "Telegram : désactivé (mets \"enabled\": true)")
    tok, chats = c["bot_token"], c["chat_ids"]
    if not tok or "COLLE" in tok or not chats or any("COLLE" in str(x) for x in chats):
        return print(KO, "Telegram : token ou identifiant de discussion non rempli dans config_gpc.json")
    base = f"{c['api_base']}/bot{tok}"
    r = requests.get(base + "/getMe", timeout=15)
    if r.status_code != 200:
        return print(KO, f"Telegram : token refusé (code {r.status_code}). Recopie le token donné par @BotFather, sans espace.")
    print(OK, "Telegram : le bot existe ->", "@" + r.json()["result"]["username"])
    for chat in chats:
        r = requests.post(base + "/sendMessage", data={"chat_id": chat, "text": "Test GPC : si tu lis ceci, Telegram fonctionne."}, timeout=15)
        if r.status_code == 200:
            print(OK, f"Telegram : message envoyé à {chat}. Regarde ton téléphone.")
        else:
            d = r.json().get("description", r.text)
            hint = {"chat not found": "Ouvre ton bot dans Telegram, appuie sur Démarrer / envoie « /start », puis relis ton identifiant avec  https://api.telegram.org/bot<TOKEN>/getUpdates",
                    "bot was blocked": "Tu as bloqué le bot : débloque-le dans Telegram."}
            print(KO, f"Telegram : {d}", "\n          ->", next((h for k, h in hint.items() if k in d), "Vérifie l'identifiant de discussion (nombre, ou négatif pour un groupe)."))


def email(c):
    if not c["enabled"]:
        return print(NA, "E-mail : désactivé (mets \"enabled\": true)")
    if not c["user"] or not c["to"] or "ton.adresse" in c["user"]:
        return print(KO, "E-mail : adresse d'envoi ou destinataire non rempli")
    if not c["password"] or "MOT_DE_PASSE" in c["password"]:
        return print(KO, "E-mail : mot de passe d'application non rempli")
    try:
        with smtplib.SMTP(c["smtp_host"], int(c["smtp_port"]), timeout=20) as s:
            s.ehlo()
            if s.has_extn("starttls"):
                s.starttls()
                s.ehlo()
            s.login(c["user"], c["password"])
            print(OK, "E-mail : connexion et identification acceptées")
            m = EmailMessage()
            m["Subject"], m["From"], m["To"] = "Test GPC", c["user"], ", ".join(c["to"])
            m.set_content("Test GPC : si tu lis ceci, l'e-mail fonctionne.")
            s.send_message(m)
            print(OK, "E-mail : message envoyé à", c["to"], "(regarde aussi les Courriers indésirables)")
    except smtplib.SMTPAuthenticationError as e:
        print(KO, f"E-mail : identifiants refusés ({e.smtp_code}).",
              "\n          -> Gmail refuse le mot de passe normal : active la validation en deux étapes puis crée un « mot de passe d'application » (16 lettres, sans espaces).")
    except Exception as e:
        print(KO, f"E-mail : {type(e).__name__}: {e}", "\n          -> Vérifie smtp_host / smtp_port (Gmail : smtp.gmail.com, 587) et la connexion internet.")


def sms_twilio(c, send):
    if not (c["account_sid"] and c["auth_token"] and c["from_number"] and c["to"]):
        return print(KO, "SMS Twilio : Account SID, Auth Token, numéro Twilio ou destinataire non rempli")
    r = requests.get(f"{c['twilio_base']}/2010-04-01/Accounts/{c['account_sid']}.json", auth=(c["account_sid"], c["auth_token"]), timeout=15)
    if r.status_code != 200:
        return print(KO, f"SMS Twilio : identifiants refusés (code {r.status_code}). Recopie l'Account SID et l'Auth Token de la page d'accueil de la console Twilio.")
    print(OK, "SMS Twilio : identifiants acceptés (compte :", r.json().get("friendly_name"), ")")
    if not send:
        return print(NA, "SMS : aucun SMS envoyé (ajoute --sms pour en envoyer UN)")
    for dest in c["to"]:
        r = requests.post(f"{c['twilio_base']}/2010-04-01/Accounts/{c['account_sid']}/Messages.json",
                          data={"To": dest, "From": c["from_number"], "Body": "Test GPC " + time.strftime("%H:%M")}, auth=(c["account_sid"], c["auth_token"]), timeout=15)
        if r.status_code in (200, 201):
            print(OK, f"SMS Twilio : accepté pour {dest[:4]}*****{dest[-2:]} (statut {r.json().get('status')}). Regarde ton téléphone.")
        else:
            j = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            hint = {21608: "Compte d'essai : le numéro destinataire doit être VERIFIE dans la console (Phone Numbers > Verified Caller IDs).",
                    21211: "Le numéro destinataire n'est pas valide (format international +212…).",
                    21408: "Le pays n'est pas autorisé : active le Maroc dans Messaging > Settings > Geo permissions.",
                    21606: "Le numéro 'From' n'est pas un numéro Twilio capable d'envoyer des SMS."}.get(j.get("code"), "")
            print(KO, f"SMS Twilio : {j.get('code')} {j.get('message', r.text[:120])}", ("\n          -> " + hint) if hint else "")


def sms(c, send):
    if not c["enabled"]:
        return print(NA, "SMS : désactivé (mets \"enabled\": true)")
    if c.get("provider") == "twilio":
        return sms_twilio(c, send)
    if not c["api_key"] or "TA_CLE" in c["api_key"] or not c["to"] or not c["username"]:
        return print(KO, "SMS : identifiant, clé API ou numéro non rempli")
    acct = c["api_url"].split("/v3/")[0] + "/v3/account"
    r = requests.get(acct, auth=(c["username"], c["api_key"]), timeout=15)
    if r.status_code != 200:
        return print(KO, f"SMS : ClickSend refuse l'identification (code {r.status_code}).",
                     "\n          -> Utilise l'identifiant (username) et la clé API de la page « API Credentials » de ClickSend, pas ton mot de passe de connexion.")
    bal = r.json().get("data", {}).get("balance")
    print(OK, f"SMS : identification acceptée. Solde du compte : {bal}")
    if not send:
        return print(NA, "SMS : aucun SMS envoyé (ajoute --sms pour en envoyer UN)")
    body = {"messages": [{"source": "gpc", "from": c["sender"], "body": "Test GPC " + time.strftime("%H:%M"), "to": t} for t in c["to"]]}
    r = requests.post(c["api_url"], json=body, auth=(c["username"], c["api_key"]), timeout=15)
    msgs = r.json().get("data", {}).get("messages", []) if r.status_code == 200 else []
    for m in msgs:
        print(OK if m.get("status") == "SUCCESS" else KO, f"SMS vers {m.get('to')} : {m.get('status')}")
    if r.status_code != 200:
        print(KO, f"SMS : code {r.status_code} {r.text[:150]}")


def push(c):
    if not c["enabled"]:
        return print(NA, "Push mobile : désactivé (mets \"enabled\": true)")
    if not c["expo_tokens"]:
        return print(KO, "Push mobile : aucun jeton Expo (forme  ExponentPushToken[...] )")
    msgs = [{"to": tk, "title": "Test GPC", "body": "Si tu lis ceci, les notifications mobiles fonctionnent.", "sound": "default"} for tk in c["expo_tokens"]]
    r = requests.post(c["api_url"], json=msgs, timeout=15)
    if r.status_code != 200:
        return print(KO, f"Push mobile : le service Expo répond {r.status_code}")
    for d in r.json().get("data", []):
        if d.get("status") == "ok":
            print(OK, "Push mobile : envoyé à Expo -> regarde ton téléphone (l'application doit être installée sur l'appareil).")
        else:
            print(KO, f"Push mobile : {d.get('message', d)}",
                  "\n          -> Le jeton change si l'application est réinstallée : relis le jeton affiché par ton application mobile.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_gpc.json")
    ap.add_argument("--sms", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.config):
        print(KO, f"Fichier {a.config} introuvable dans {os.getcwd()}.\n       -> Copie config_gpc.example.json en config_gpc.json, remplis-le, puis relance.")
        return
    try:
        n = Notifier(a.config)
    except json.JSONDecodeError as e:
        size = os.path.getsize(a.config)
        print(KO, f"{a.config} n'est pas un JSON valide : {e}.")
        print("       ->", "Le fichier est VIDE (0 octet)." if size == 0 else f"Le fichier fait {size} octets : vérifie les guillemets droits \"...\" et les virgules.")
        print("       -> Répare-le en une commande :  python fill_config_from_old.py   (il recrée un modèle propre et le remplit)")
        return
    c = n.cfg
    print(f"Configuration lue : {os.path.abspath(a.config)}\n")
    for name, fn in (("Telegram", lambda: telegram(c["telegram"])), ("Push mobile", lambda: push(c["push"])), ("E-mail", lambda: email(c["email"])), ("SMS", lambda: sms(c["sms"], a.sms))):
        try:
            fn()
        except requests.RequestException as e:
            print(KO, f"{name} : pas de réponse du serveur ({type(e).__name__}). Vérifie ta connexion internet.")
        print()


if __name__ == "__main__":
    main()