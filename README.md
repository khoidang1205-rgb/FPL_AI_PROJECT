# FPL AI – Player Point Predictor

This project is a small Fantasy Premier League (FPL) tool that:

- Builds a historical FPL dataset using the official FPL API.
- Trains and evaluates multiple regression models:
  - Baseline = last 5 matches average (`roll5_points`)
  - Linear Regression
  - Ridge Regression
  - XGBoost Regression
- Hosts a local Flask website where you can:
  - Predict the next few gameweeks’ points for any FPL player.
  - See a Top N list of players based on predicted total points over the next N gameweeks.

The goal is to demonstrate an end-to-end ML pipeline for FPL:  
**data → features → models → evaluation → interactive demo.**

---

## 1. Requirements

- **Python** 3.10 or newer
- **Internet connection** (to call the official FPL API)
- Recommended: **virtual environment** (so packages don’t mess with your global Python)

Python packages used:

- `flask`
- `requests`
- `numpy`
- `pandas`
- `xgboost`
- `scikit-learn`

---

## 2. Project Structure

Typical layout:

```text
FPL_AI/
├─ app.py                       # Flask web app (local website)
├─ train_model.py               # Builds dataset + trains models, saves CSV
├─ fpl_dataset_with_features.csv  # Created by train_model.py (required by app.py)
├─ .fpl_cache/                  # Cached FPL API responses (auto-created)
└─ (optional) requirements.txt
