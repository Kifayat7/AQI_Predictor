"""Run once: loads the last 60 days of data into an empty Hopsworks project."""
import os
import sys
import time

import pandas as pd
import requests
from dotenv import load_dotenv

sys.path.append(os.path.dirname(__file__))
from fetch_load import load_to_hopsworks

LAT, LON, DAYS = 24.8607, 67.0011, 60


def get_json(url, params):
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    return response.json()


def build_dataframe(api_key):
    end = int(time.time())
    pollution = get_json(
        "https://api.openweathermap.org/data/2.5/air_pollution/history",
        {"lat": LAT, "lon": LON, "start": end - DAYS * 86400, "end": end, "appid": api_key},
    )["list"]
    air = pd.DataFrame(
        [{"timestamp_int": p["dt"], "aqi": p["main"]["aqi"],
          **{k: p["components"][k] for k in ["co", "no2", "o3", "so2", "pm2_5", "pm10"]}}
         for p in pollution]
    )

    # Weather history from Open-Meteo (free, no key needed)
    names = {
        "temperature_2m": "temp", "apparent_temperature": "feels_like",
        "surface_pressure": "pressure", "relative_humidity_2m": "humidity",
        "wind_speed_10m": "wind_speed", "cloud_cover": "clouds",
    }
    hourly = get_json(
        "https://api.open-meteo.com/v1/forecast",
        {"latitude": LAT, "longitude": LON, "past_days": DAYS + 1, "forecast_days": 1,
         "hourly": ",".join(names), "timeformat": "unixtime", "wind_speed_unit": "ms"},
    )["hourly"]
    weather = pd.DataFrame(hourly).rename(columns={"time": "timestamp_int", **names})

    df = air.merge(weather, on="timestamp_int").dropna()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_int"], unit="s")
    df["latitude"], df["longitude"] = LAT, LON

    # Same column types as fetch_load.py
    floats = ["co", "no2", "o3", "so2", "pm2_5", "pm10", "temp", "feels_like", "wind_speed", "pressure"]
    ints = ["timestamp_int", "aqi", "humidity", "clouds"]
    df[floats] = df[floats].astype("float64")
    df[ints] = df[ints].astype("int64")
    return df


if __name__ == "__main__":
    load_dotenv()
    data = build_dataframe(os.environ["OPENWEATHER_API_KEY"])
    print(f"Uploading {len(data)} rows...")
    load_to_hopsworks(data, os.environ["HOPSWORKS_PROJECT_NAME"])
