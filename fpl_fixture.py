from fpl_data import load_fpl_data
from sklearn.ensemble import RandomForestRegressor
import pandas as pd
import requests
import numpy as np


BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"


def get_next_gw_id() -> int:
    """Get the ID of the next gameweek."""
    data = requests.get(BOOTSTRAP_URL).json()
    for ev in data["events"]:
        if ev.get("is_next"):
            return ev["id"]
    # fallback: first unfinished event
    for ev in data["events"]:
        if not ev.get("finished", False):
            return ev["id"]
    # if everything is finished, just use the last one
    return data["events"][-1]["id"]


def build_team_fixture_table(event_id: int) -> pd.DataFrame:
    """
    For a given gameweek, build a table with one row per TEAM:
    columns: team, opponent, is_home, fixture_difficulty
    """
    fixtures = requests.get(f"{FIXTURES_URL}?event={event_id}").json()

    rows = []
    for fx in fixtures:
        # home team row
        rows.append(
            {
                "team": fx["team_h"],
                "opponent": fx["team_a"],
                "is_home": True,
                "fixture_difficulty": fx["team_h_difficulty"],
            }
        )
        # away team row
        rows.append(
            {
                "team": fx["team_a"],
                "opponent": fx["team_h"],
                "is_home": False,
                "fixture_difficulty": fx["team_a_difficulty"],
            }
        )

    return pd.DataFrame(rows)


def apply_fixture_scaling(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach next fixture info to each player and scale their predicted score
    based on fixture difficulty.
    """
    next_gw = get_next_gw_id()
    team_fixtures = build_team_fixture_table(next_gw)

    # Merge fixture info onto players by team ID
    df = df.merge(team_fixtures, on="team", how="left")

    # Map difficulty (1–5) to a multiplier.
    # You can tune these numbers to your taste.
    difficulty_scale = {
        1: 1.30,  # very easy
        2: 1.15,  # easy
        3: 1.00,  # neutral
        4: 0.85,  # hard
        5: 0.70,  # very hard
    }

    df["fixture_multiplier"] = df["fixture_difficulty"].map(difficulty_scale)
    df["fixture_multiplier"] = df["fixture_multiplier"].fillna(1.0)

    # New fixture-adjusted score
    df["fixture_adj_score"] = df["predicted_score"] * df["fixture_multiplier"]

    return df


def main():
    # 1. Load and clean player data
    df = load_fpl_data()

    # 2. Prepare features/target
    X = df.drop(columns=["web_name", "total_points"])
    y = df["total_points"]

    # 3. Train model
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)

    # 4. Baseline prediction (overall strength)
    df["predicted_score"] = model.predict(X)

    # 5. Apply fixture-based scaling for the NEXT gameweek
    df_scaled = apply_fixture_scaling(df)

    # 6. Show demo outputs
    print("\n==== TOP 15 PLAYERS (FIXTURE-ADJUSTED) ====\n")
    cols = [
        "web_name",
        "team",
        "predicted_score",
        "fixture_difficulty",
        "fixture_multiplier",
        "fixture_adj_score",
    ]
    print(
        df_scaled.sort_values("fixture_adj_score", ascending=False)[cols].head(15)
    )


if __name__ == "__main__":
    main()
