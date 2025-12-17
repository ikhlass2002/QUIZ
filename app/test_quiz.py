import requests

url = "http://127.0.0.1:5000/submit_quiz"
answers = {
    "1": "Grasse",
    "2": "Oui, par moments",
    "3": "25-30 ans",
    "4": "Oui, souvent",
    "5": "Oui, occasionnellement",
    "6": "Non",
    "7": "Oui, taches ou irrégularités"
}

response = requests.post(url, json={"answers": answers})
print(response.json())
