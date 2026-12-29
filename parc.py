"""Registre des machines de l'atelier et de leurs interventions, en lecture seule.

Fichiers : data/parc_machines.csv et data/interventions.csv (données fictives).
"""
import calendar
import csv
import re
from datetime import date

from config import INTERVENTIONS, PARC_MACHINES

# « tour 3 », « Tour n°3 », « compresseur 2 »... mais pas « compresseur 2 étages » ni « compresseur 15 kW »
IDENTIFIANT = re.compile(r"\b(tour|compresseur|comp)[\s-]*(?:n°\s*)?0*(\d+)\b"
                         r"(?![.,]?\d)(?!\s*(?:étages?|pistons?|bars?|kw|cv|ch|litres?|l|m3|tr|mors)\b)", re.IGNORECASE)


def ecrire_identifiants(texte):
    """« le tour 3 » devient « le TOUR-03 », « compresseur 2 » devient « COMP-02 » : le format du registre."""
    return IDENTIFIANT.sub(lambda m: f"{m[1][:4].upper()}-{int(m[2]):02d}", texte)


def machines():
    """{identifiant: ligne du registre}"""
    with open(PARC_MACHINES, newline="", encoding="utf-8") as f:      # ouverture en lecture uniquement
        return {m["machine_id"]: m for m in csv.DictReader(f)}


def _ajouter_mois(jour, mois):
    """31 août + 6 mois = 28 février : on s'arrête au dernier jour du mois."""
    annees, reste = divmod(jour.month - 1 + mois, 12)
    annee, mois_final = jour.year + annees, reste + 1
    return date(annee, mois_final, min(jour.day, calendar.monthrange(annee, mois_final)[1]))


def _fiche(machine):
    """Fiche d'une machine, avec l'échéance et le retard calculés ici :
    un LLM de 7B se trompe facilement dans un calcul de dates."""
    echeance = _ajouter_mois(date.fromisoformat(machine["derniere_vidange"]), int(machine["intervalle_mois"]))
    jours = (echeance - date.today()).days
    statut = f"EN RETARD de {-jours} jours, depuis le {echeance}" if jours < 0 else f"à jour, prochaine vidange dans {jours} jours"
    return {**machine, "prochaine_echeance": echeance.isoformat(), "statut": statut}


def verifier_machine(machine_id):
    """Renvoie la ligne du registre, ou lève ValueError avec la liste des machines connues."""
    parc = machines()
    if machine_id not in parc:
        raise ValueError(f"Machine « {machine_id} » introuvable. Machines connues : {', '.join(parc)}.")
    return parc[machine_id]


def historique(machine_id):
    """Fiche d'une machine avec ses interventions, ou fiches de tout le parc avec TOUTES."""
    if machine_id == "TOUTES":
        return [_fiche(m) for m in machines().values()]
    fiche = _fiche(verifier_machine(machine_id))
    with open(INTERVENTIONS, newline="", encoding="utf-8") as f:
        passees = [{c: v for c, v in i.items() if c != "equipment_id"}
                   for i in csv.DictReader(f) if i["equipment_id"] == machine_id]
    return [{**fiche, "interventions": sorted(passees, key=lambda i: i["date"], reverse=True)}]
