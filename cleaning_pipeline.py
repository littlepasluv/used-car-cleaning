"""Reusable cleaning + feature engineering for used_car_listings.csv (Task 2).

Usage:
    python cleaning_pipeline.py            # writes the clean and model-ready CSVs
    from cleaning_pipeline import run_pipeline

Rule-based steps (clean_listings) use no statistics from the data, so they are safe to run
before the train/test split. Every learned value (fill medians, scaler means) is fitted on
the TRAINING part only, in fit_preprocessor(), and then applied to test with transform().
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REFERENCE_YEAR = 2025
LOG = []  # cleaning log: one dict per step


def log_step(name, before, after, why):
    LOG.append({"Step": len(LOG) + 1, "What you did": name, "Rows before": before,
                "Rows after": after, "Why": why})
    print(f"{len(LOG):2d}. {name:48s} rows before: {before:5d}  after: {after:5d}")


CITY_MAP = {"bangalore": "Bengaluru", "new delhi": "Delhi"}
FUEL_MAP = {"petrol": "Petrol", "diesel": "Diesel", "cng": "CNG", "electric": "Electric"}
TRANS_MAP = {"m": "Manual", "a": "Automatic", "manual": "Manual", "automatic": "Automatic"}


def clean_listings(df: pd.DataFrame, reset_log: bool = True) -> pd.DataFrame:
    """Deterministic cleaning rules. Same input -> same output."""
    if reset_log:
        LOG.clear()
    df = df.copy()

    n = len(df); df = df.drop_duplicates()
    log_step("Drop exact duplicate rows", n, len(df), "Same row twice adds no information and over-weights it")

    n = len(df); df = df.drop_duplicates(subset=[c for c in df.columns if c != "listing_id"])
    log_step("Drop re-posted listings (same car, new id)", n, len(df), "Every column except listing_id is equal, so it is the same car")

    n = len(df)
    df = df.drop_duplicates(subset="listing_id")
    log_step("Drop repeated listing_id", n, len(df), "listing_id must be unique; kept the first")

    n = len(df)
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].str.strip()
    df["fuel"] = df["fuel"].str.lower().map(FUEL_MAP)
    df["transmission"] = df["transmission"].str.lower().map(TRANS_MAP)
    city = df["city"].str.lower()
    df["city"] = city.map(CITY_MAP).fillna(city.str.title())
    log_step("Fix labels: spaces, case, M/A, city names", n, len(df), "'delhi', 'Delhi ' and 'New Delhi' are one city; no rows removed")

    n = len(df)
    for c in ["year", "km_driven", "engine_cc", "mileage_kmpl", "price_lakh"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["owners"] = df["owners"].replace("", np.nan)
    for c in ["make", "body_type", "fuel", "transmission", "owners", "city", "seller_type"]:
        df[c] = df[c].astype("category")
    log_step("Fix types: numbers to numeric, labels to category", n, len(df), "Correct types for maths and encoding; no rows removed")

    n = len(df)
    bad_km = (df["km_driven"] < 100) | (df["km_driven"] > 500_000)
    df = df[~bad_km]
    log_step("Drop impossible km_driven (<100 or >500,000)", n, len(df), "Used cars with ~0 km, or 777777/999999/1.5M km, are entry errors; too few to guess")

    n = len(df)
    typo = df["price_lakh"] > 100
    df.loc[typo, "price_lakh"] = df.loc[typo, "price_lakh"] / 100
    df = df[df["price_lakh"] >= 0.2]
    log_step("Fix price typos (>100 /100), drop price <0.2 lakh", n, len(df), "980 lakh for a small car is a missing decimal point (9.80); 0 or 0.01 lakh is not a real price")

    n = len(df)
    ev = df["fuel"] == "Electric"
    df.loc[ev, ["engine_cc", "mileage_kmpl"]] = 0
    df["owners"] = df["owners"].cat.add_categories("Unknown").fillna("Unknown")
    log_step("Missing: EV engine/mileage = 0, owners = 'Unknown'", n, len(df), "EVs have no engine or km/l (0 + is_electric flag); a blank owner may itself be a signal, so keep it as its own group")
    return df.reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """New features. None uses the price (the target), so there is no leakage."""
    n = len(df); df = df.copy()
    df["car_age"] = REFERENCE_YEAR - df["year"]
    df["km_per_year"] = (df["km_driven"] / df["car_age"].clip(lower=1)).round(0)
    df["age_group"] = pd.cut(df["car_age"], [0, 3, 6, 10, 100], labels=["0-3 yrs", "4-6 yrs", "7-10 yrs", "10+ yrs"])
    df["is_electric"] = (df["fuel"] == "Electric").astype(int)
    df["is_metro"] = df["city"].isin(["Delhi", "Mumbai", "Bengaluru", "Chennai", "Kolkata", "Hyderabad"]).astype(int)
    df["owner_rank"] = df["owners"].map({"1st": 1, "2nd": 2, "3rd or more": 3, "Unknown": np.nan}).astype(float)
    log_step("Add 6 features (age, km/year, age group, EV, metro, owner rank)", n, len(df), "Feature creation; no rows removed")
    return df


NUMERIC = ["car_age", "km_driven", "km_per_year", "engine_cc", "mileage_kmpl", "owner_rank"]
ONE_HOT = ["make", "body_type", "fuel", "city", "seller_type", "owners"]
AGE_ORDER = {"0-3 yrs": 0, "4-6 yrs": 1, "7-10 yrs": 2, "10+ yrs": 3}


def fit_preprocessor(train: pd.DataFrame) -> dict:
    """Learn fill values and scaling from TRAINING data only."""
    fuel_car = train[train["fuel"] != "Electric"]
    return {
        "mileage_median": fuel_car.groupby(["fuel", "body_type"], observed=True)["mileage_kmpl"].median().to_dict(),
        "mileage_overall": fuel_car["mileage_kmpl"].median(),
        "owner_rank_median": train["owner_rank"].median(),
        "categories": {c: sorted(train[c].astype(str).unique()) for c in ONE_HOT},
    }


def _fill(df, p):
    df = df.copy()
    key = list(zip(df["fuel"].astype(str), df["body_type"].astype(str)))
    group_fill = pd.Series([p["mileage_median"].get(k, p["mileage_overall"]) for k in key], index=df.index)
    df["mileage_kmpl"] = df["mileage_kmpl"].fillna(group_fill)
    df["owner_rank"] = df["owner_rank"].fillna(p["owner_rank_median"])
    return df


def transform(df: pd.DataFrame, p: dict, stats: dict | None = None):
    """Fill, encode and scale. Pass stats=None for train (fits the scaler), reuse it for test."""
    df = _fill(df, p)
    out = pd.DataFrame(index=df.index)
    out["transmission_auto"] = (df["transmission"] == "Automatic").astype(int)
    out["age_group_ord"] = df["age_group"].astype(str).map(AGE_ORDER)
    out["is_electric"] = df["is_electric"]; out["is_metro"] = df["is_metro"]
    if stats is None:
        stats = {c: (df[c].mean(), df[c].std()) for c in NUMERIC}
    for c in NUMERIC:
        out[c + "_scaled"] = (df[c] - stats[c][0]) / stats[c][1]
    for c in ONE_HOT:  # fixed category list from train -> same columns in test
        for cat in p["categories"][c][1:]:  # drop first level to avoid redundancy
            out[f"{c}_{cat}"] = (df[c].astype(str) == cat).astype(int)
    out["price_lakh"] = df["price_lakh"].values
    return out, stats


def run_pipeline(path="used_car_listings.csv", test_size=0.2, seed=42):
    raw = pd.read_csv(path)
    clean = add_features(clean_listings(raw))
    train, test = train_test_split(clean, test_size=test_size, random_state=seed)
    n = len(clean)
    log_step("Train/test split 80/20 (seed 42)", n, len(train) + len(test), f"train={len(train)}, test={len(test)}; fill values and scaler fitted on train only")
    p = fit_preprocessor(train)
    train_clean, test_clean = _fill(train, p), _fill(test, p)
    X_train, stats = transform(train, p)
    X_test, _ = transform(test, p, stats)
    log_step("Fill mileage (train median by fuel+body), encode, scale", n, len(X_train) + len(X_test), "Median is robust to outliers; one-hot for nominal labels, ordinal for ordered ones")
    pd.concat([train_clean, test_clean]).sort_index().to_csv("used_car_listings_clean.csv", index=False)
    X_train.to_csv("train_model_ready.csv", index=False)
    X_test.to_csv("test_model_ready.csv", index=False)
    pd.DataFrame(LOG).to_csv("cleaning_log.csv", index=False)
    return clean, X_train, X_test, pd.DataFrame(LOG)


if __name__ == "__main__":
    run_pipeline()
