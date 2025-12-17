import json
import os
from datetime import datetime

# Chemin vers le fichier d'historique
HISTORY_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "history.json")

def load_history():
    """
    Charge l'historique depuis le fichier JSON.
    Retourne une liste vide si le fichier n'existe pas ou est vide.
    """
    if not os.path.exists(HISTORY_PATH) or os.path.getsize(HISTORY_PATH) == 0:
        return []
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            # Si le fichier est corrompu, on le réinitialise
            return []

def save_history_entry(entry: dict):
    """
    Sauvegarde une entrée dans l'historique.
    Ajoute un timestamp UTC automatiquement.
    """
    history = load_history()
    entry["timestamp"] = datetime.utcnow().isoformat()
    history.append(entry)

    # S'assure que le dossier existe
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
