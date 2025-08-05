import requests as req
import json
from datetime import datetime

api_token = "2dde3ffca4d1411380f97bb87cc64bac"
headers = {
    "X-Auth-Token": api_token,
    "Content-Type": "application/json"
}

def calculate_age(dob_str):
    birth_date = datetime.strptime(dob_str, "%Y-%m-%d")
    today = datetime.today()
    return today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))

def fetch_team_players(team_id):
    url = f"https://api.football-data.org/v4/teams/{team_id}"
    response = req.get(url, headers=headers)

    if response.status_code == 200:
        team_data = response.json()
        players = team_data.get("squad", [])
        
        enriched_players = []
        for player in players:
            enriched_players.append({
                "id": player["id"],
                "name": player["name"],
                "position": player["position"],
                "nationality": player["nationality"],
                "age": calculate_age(player["dateOfBirth"]),
                "club": team_data["name"]
            })

        with open("players_data.json", "w", encoding="utf-8") as file:
            json.dump(enriched_players, file, indent=4, ensure_ascii=False)

        print(f"{len(enriched_players)} players fetched and saved successfully.")
    else:
        print(f"Failed to fetch players data. Status code: {response.status_code}")
        print(f"Response: {response.text}")

if __name__ == "__main__":
    fetch_team_players(team_id=86)
