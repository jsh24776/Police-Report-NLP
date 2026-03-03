import requests

prompt = """
Extract the following from the police report.

Return ONLY this format:

Crime Type:
Location:
Date/Time:
Suspect:
Victim:
Summary:

Report:
A man was arrested at 9 pm near Rizal Park for driving under the influence after hitting two vehicles and injuring three pedestrians.
"""

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "mistral:7b-instruct-q4_0",
        "prompt": prompt,
        "stream": False
    }
)

print(response.json()["response"])
