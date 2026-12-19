"""Общий код для приложения app.py: загрузка данных, исправление хронологии, признаки.

Логика build_features и исправления хронологии должна совпадать с ноутбуком Final_solution_Case_6.ipynb
(разделы 1 и 4): иначе признаки при инференсе будут отличаться от обучающих.
"""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "hgb_forecast.joblib"
TEST_START = pd.Timestamp("2018-11-01")      # как в ноутбуке: до этой даты модель обучалась (dev)

SENSORS = ["lag_kvarh", "lead_kvarh", "lag_pf", "lead_pf"]
RENAME = {
    "Usage_kWh": "y",
    "Lagging_Current_Reactive.Power_kVarh": "lag_kvarh",
    "Leading_Current_Reactive_Power_kVarh": "lead_kvarh",
    "Lagging_Current_Power_Factor": "lag_pf",
    "Leading_Current_Power_Factor": "lead_pf",
    "CO2(tCO2)": "co2",
}


def find_data_path(name: str = "Steel_industry_data.csv") -> Path:
    """STEEL_DATA_PATH -> иначе data/<name> рядом с приложением."""
    env = os.environ.get("STEEL_DATA_PATH")
    if env:
        return Path(env)
    cand = ROOT / "data" / name
    if cand.exists():
        return cand
    raise FileNotFoundError(f"Не найден {cand}. Положите CSV в data/ или задайте STEEL_DATA_PATH.")


def load_clean_data(path: Path | None = None) -> pd.DataFrame:
    """Читает CSV и исправляет хронологию: запись 00:00 (NSM == 0) относится к следующим суткам."""
    df = pd.read_csv(path or find_data_path(), encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
    df.loc[df["NSM"] == 0, "date"] += pd.Timedelta(days=1)
    df = df.sort_values("date").reset_index(drop=True)
    assert (df["date"].diff().dropna() == pd.Timedelta("15min")).all(), "ряд не регулярный"
    df = df.rename(columns=RENAME)
    df["dow"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["hour"] = df["date"].dt.hour
    return df.drop(columns=["WeekStatus", "Day_of_week"])


def build_features(frame: pd.DataFrame, lags: list[int]) -> pd.DataFrame:
    """Копия build_features из ноутбука. Все признаки от цели/датчиков берутся из прошлого (shift >= 1)."""
    d = frame.set_index("date")[["y"] + SENSORS].copy()
    t = d.index
    d["NSM"] = t.hour * 3600 + t.minute * 60
    d["dow"] = t.dayofweek
    d["is_weekend"] = (t.dayofweek >= 5).astype(int)
    d["tod_sin"] = np.sin(2 * np.pi * d["NSM"] / 86400)
    d["tod_cos"] = np.cos(2 * np.pi * d["NSM"] / 86400)
    for k in lags:
        d[f"y_lag{k}"] = d["y"].shift(k)
    past = d["y"].shift(1)
    d["y_roll_mean_4"] = past.rolling(4).mean()
    d["y_roll_std_4"] = past.rolling(4).std()
    for c in SENSORS:
        d[f"{c}_lag1"] = d[c].shift(1)
    return d.dropna()


def load_bundle(path: Path = MODEL_PATH) -> dict:
    """{'model': Pipeline, 'features': [...], 'lags': [...]}, сохранён в ноутбуке (раздел 10.3)."""
    return joblib.load(path)
