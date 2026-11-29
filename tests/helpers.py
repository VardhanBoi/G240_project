"""Builds small fake fisheries data with all seven problems planted. Used by tests (no CSV needed).
Rehearsal: python tests/helpers.py /tmp/rehearsal   -> writes train/later/holdout CSVs. Never commit them."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BOATS = ["country_boat", "motorised", "trawler"]
HARBOURS = ["North Jetty", "South Jetty", "Lagoon"]


def make_clean(n, start, days, seed, with_target=True, temp_shift=0.0, prefix="R"):
    r = np.random.default_rng(seed)
    df = pd.DataFrame({
        "record_id": [f"{prefix}{i:04d}" for i in range(n)],
        "date": (pd.Timestamp(start) + pd.to_timedelta(r.integers(0, days, n), unit="D")).strftime("%Y-%m-%d"),
        "trip_hours": r.uniform(2, 14, n).round(2),
        "distance_from_shore_km": r.uniform(2, 80, n).round(2),
        "crew": r.integers(2, 10, n),
        "wave_height_m": r.uniform(0.3, 3.5, n).round(2),
        "water_temp_c": (r.normal(27, 2, n) + temp_shift).round(2),
        "net_length_m": r.uniform(50, 400, n).round(1),
        "boat": r.choice(BOATS, n),
        "harbour": r.choice(HARBOURS, n),
    })
    if with_target:
        eff = df.boat.map({"country_boat": 0.7, "motorised": 1.0, "trawler": 1.5})
        df["catch_kg"] = (20 + 12 * df.trip_hours * eff + 0.8 * df.net_length_m - 6 * df.wave_height_m
                          + 3 * df.crew + r.normal(0, 15, n)).clip(lower=20).round(1)
    return df.sort_values("date").reset_index(drop=True)


def make_messy(n=800, seed=1):
    r = np.random.default_rng(seed)
    df = make_clean(n, "2026-01-01", 181, seed)
    df["ticket_weight_kg"] = (df.catch_kg * 1.01).round(1)                       # leaking column
    df.loc[df.harbour == "Lagoon", "distance_from_shore_km"] *= 1000             # unit mix-up
    df.loc[r.choice(n, 12, replace=False), "water_temp_c"] = -999                # sentinel
    stuck = (df.date >= "2026-03-03") & (df.date <= "2026-03-28")                # stuck sensor
    df.loc[stuck, "wave_height_m"] = 1.7
    df.loc[r.choice(np.where(df.catch_kg > 0)[0], 8, replace=False), "catch_kg"] *= 10   # typos
    variants = {"motorised": ["Motorised ", "MOTORISED", "motorized."], "trawler": ["TRAWLER", "trawle.", "Trawler "]}
    for i in r.choice(n, 60, replace=False):                                     # spelling
        b = df.at[i, "boat"]
        if b in variants:
            df.at[i, "boat"] = r.choice(variants[b])
    df = pd.concat([df, df.sample(15, random_state=2)], ignore_index=True)       # duplicates
    return df


def make_bundle(seed=1):
    train = make_messy(800, seed)
    later = make_clean(300, "2026-07-01", 62, seed + 10, temp_shift=3.0, prefix="L")
    holdout = make_clean(250, "2026-09-01", 30, seed + 20, with_target=False, prefix="H")
    return train, later, holdout


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "rehearsal")
    out.mkdir(parents=True, exist_ok=True)
    for name, df in zip(["train", "later", "holdout_features"], make_bundle()):
        df.to_csv(out / f"{name}.csv", index=False)
    print("written to", out)
