"""End-to-end checks for the three required recommendation states."""

import os

import pandas as pd
import requests


BASE_URL = os.getenv("RECSYS_URL", "http://127.0.0.1:8000")
ARTIFACT_DIR = os.getenv("RECSYS_ARTIFACT_DIR", "artifacts")


def request_recommendations(user_id: int) -> dict:
    response = requests.get(f"{BASE_URL}/recommendations/{user_id}", params={"limit": 10}, timeout=15)
    response.raise_for_status()
    return response.json()


def clear_history(user_id: int) -> None:
    response = requests.delete(f"{BASE_URL}/history/{user_id}", timeout=15)
    response.raise_for_status()


def main() -> None:
    personal = pd.read_parquet(f"{ARTIFACT_DIR}/personal_als.parquet").sort_values(["user_id", "rank"])
    similar = pd.read_parquet(f"{ARTIFACT_DIR}/similar.parquet").sort_values(["track_id", "rank"])
    popular = pd.read_parquet(f"{ARTIFACT_DIR}/top_popular.parquet").sort_values("rank")
    known_user = int(personal["user_id"].iloc[0])
    unknown_user = -1
    seed_track = int(similar["track_id"].iloc[0])

    print("Scenario 1 - no personal recommendations")
    clear_history(unknown_user)
    answer = request_recommendations(unknown_user)
    expected = popular["track_id"].astype(int).head(10).tolist()
    print(answer)
    assert answer["source"] == "top_popular" and answer["recommendations"] == expected
    print("PASS: top popular fallback\n")

    print("Scenario 2 - personal recommendations without online history")
    clear_history(known_user)
    answer = request_recommendations(known_user)
    expected = personal.loc[personal["user_id"] == known_user, "track_id"].astype(int).head(10).tolist()
    print(answer)
    assert answer["source"] == "personal" and answer["recommendations"] == expected
    print("PASS: personal ALS recommendations\n")

    print("Scenario 3 - personal recommendations with online history")
    requests.post(f"{BASE_URL}/events", json={"user_id": known_user, "track_id": seed_track}, timeout=15).raise_for_status()
    answer = request_recommendations(known_user)
    online_first = int(similar.loc[similar["track_id"] == seed_track, "similar_track_id"].iloc[0])
    personal_candidates = set(personal.loc[personal["user_id"] == known_user, "track_id"].astype(int))
    print(answer)
    assert answer["source"] == "mixed" and answer["online_count"] > 0 and answer["offline_count"] > 0
    assert answer["recommendations"][0] == online_first
    assert any(track in personal_candidates for track in answer["recommendations"])
    assert seed_track not in answer["recommendations"]
    print("PASS: online and offline sources mixed, listened track excluded\n")

    print("Scenario 4 - online history without personal recommendations")
    clear_history(unknown_user)
    requests.post(
        f"{BASE_URL}/events",
        json={"user_id": unknown_user, "track_id": seed_track},
        timeout=15,
    ).raise_for_status()
    answer = request_recommendations(unknown_user)
    print(answer)
    assert answer["source"] == "mixed_online_top_popular"
    assert answer["online_count"] > 0 and answer["offline_count"] > 0
    assert seed_track not in answer["recommendations"]
    print("PASS: source reports online and top-popular mixing\nAll scenarios passed.")


if __name__ == "__main__":
    main()
