from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.pipeline.config import RAW_DIR, ensure_dirs


VEHICLE_TYPES = ["car", "motorbike", "truck"]
PLANS = ["guest", "monthly", "vip"]


def _sample_gender(size: int, rng: np.random.Generator) -> list[str]:
    return rng.choice(["male", "female"], size=size, p=[0.58, 0.42]).tolist()


def generate_users(n_users: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    users = pd.DataFrame(
        {
            "user_id": np.arange(1, n_users + 1),
            "gender": _sample_gender(n_users, rng),
            "plan_type": rng.choice(PLANS, size=n_users, p=[0.65, 0.28, 0.07]),
            "registered_at": pd.to_datetime("2024-01-01")
            + pd.to_timedelta(rng.integers(0, 700, size=n_users), unit="h"),
        }
    )
    return users


def generate_vehicle_registry(users: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    n_users = len(users)
    vehicle_count = rng.choice([1, 1, 1, 2], size=n_users)

    rows: list[dict] = []
    vehicle_id = 1
    for idx, user_id in enumerate(users["user_id"]):
        for _ in range(vehicle_count[idx]):
            rows.append(
                {
                    "vehicle_id": vehicle_id,
                    "user_id": int(user_id),
                    "vehicle_type": rng.choice(VEHICLE_TYPES, p=[0.45, 0.5, 0.05]),
                    "plate_number": f"29A-{rng.integers(10000, 99999)}",
                }
            )
            vehicle_id += 1

    return pd.DataFrame(rows)


def generate_parking_events(
    vehicles: pd.DataFrame,
    days: int = 45,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 2)
    start_time = datetime.now() - timedelta(days=days)
    all_events: list[dict] = []
    event_id = 1

    for day_offset in range(days):
        day_base = start_time + timedelta(days=day_offset)

        weekday = day_base.weekday()
        base_volume = 650 if weekday < 5 else 420
        n_visits = int(max(220, rng.normal(base_volume, 80)))

        sampled_vehicles = vehicles.sample(n=min(n_visits, len(vehicles)), replace=True, random_state=seed + day_offset)

        for _, row in sampled_vehicles.iterrows():
            hour = int(np.clip(rng.normal(8 if weekday < 5 else 10, 3), 0, 23))
            minute = int(rng.integers(0, 60))
            entry_time = day_base.replace(hour=hour, minute=minute, second=0, microsecond=0)

            stay_minutes = int(np.clip(rng.normal(160 if weekday < 5 else 120, 70), 20, 720))
            exit_time = entry_time + timedelta(minutes=stay_minutes)

            price_per_hour = 7000 if row["vehicle_type"] == "motorbike" else 18000
            amount = round((stay_minutes / 60.0) * price_per_hour, 0)

            all_events.append(
                {
                    "event_id": event_id,
                    "vehicle_id": int(row["vehicle_id"]),
                    "user_id": int(row["user_id"]),
                    "entry_time": entry_time,
                    "exit_time": exit_time,
                    "duration_minutes": stay_minutes,
                    "gate_in": int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2])),
                    "gate_out": int(rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2])),
                    "payment_amount": amount,
                }
            )
            event_id += 1

    events = pd.DataFrame(all_events)
    events["entry_time"] = pd.to_datetime(events["entry_time"])
    events["exit_time"] = pd.to_datetime(events["exit_time"])
    return events


def build_raw_data() -> None:
    ensure_dirs()
    users = generate_users()
    vehicles = generate_vehicle_registry(users)
    events = generate_parking_events(vehicles)

    users.to_csv(RAW_DIR / "users.csv", index=False)
    vehicles.to_csv(RAW_DIR / "vehicles.csv", index=False)
    events.to_csv(RAW_DIR / "parking_events.csv", index=False)


if __name__ == "__main__":
    build_raw_data()
    print("Raw parking data generated successfully.")
