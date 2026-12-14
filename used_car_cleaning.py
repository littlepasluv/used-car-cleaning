"""Clean used-car listing CSV files and derive basic vehicle features."""

import argparse
import csv
import re
from datetime import date
from pathlib import Path


ALIASES = {
    "price": "selling_price",
    "km": "km_driven",
    "kilometers_driven": "km_driven",
}
NUMERIC_COLUMNS = {
    "year": int,
    "selling_price": float,
    "km_driven": float,
    "mileage": float,
    "engine": float,
    "max_power": float,
    "seats": float,
}
NUMBER_PATTERN = re.compile(r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)")


def normalize_column_name(name):
    normalized = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")
    return ALIASES.get(normalized, normalized)


def parse_number(value):
    """Extract the first numeric value from a listing field, or return None."""
    if value is None:
        return None
    match = NUMBER_PATTERN.search(str(value).replace(",", ""))
    if not match:
        return None
    try:
        return float(match.group())
    except ValueError:
        return None


def clean_rows(rows, fieldnames, reference_year=None):
    """Return cleaned listing dictionaries and their output column names."""
    if reference_year is None:
        reference_year = date.today().year
    columns = []
    for field in fieldnames:
        name = normalize_column_name(field)
        if name and name not in columns:
            columns.append(name)
    if "year" not in columns or "selling_price" not in columns:
        raise ValueError("CSV must include year and selling_price (or price) columns")

    output_columns = columns + [
        name for name in ("vehicle_age", "price_per_km") if name not in columns
    ]
    cleaned = []
    seen = set()

    for source in rows:
        row = {}
        for field, value in source.items():
            name = normalize_column_name(field)
            if name in columns and name not in row:
                row[name] = value.strip() if isinstance(value, str) else value
        row = {name: row.get(name, "") for name in columns}

        for name, converter in NUMERIC_COLUMNS.items():
            if name in row:
                number = parse_number(row[name])
                if number is None:
                    row[name] = ""
                elif converter is int:
                    row[name] = int(number) if number.is_integer() else ""
                else:
                    row[name] = number

        year = row.get("year")
        price = row.get("selling_price")
        if not isinstance(year, int) or not 1886 <= year <= reference_year:
            continue
        if not isinstance(price, float) or price <= 0:
            continue

        for name in ("km_driven", "mileage", "engine", "max_power", "seats"):
            if isinstance(row.get(name), float) and row[name] <= 0:
                row[name] = ""
        km_driven = row.get("km_driven")
        row["vehicle_age"] = reference_year - year
        row["price_per_km"] = (
            round(price / km_driven, 2)
            if isinstance(km_driven, float) and km_driven > 0
            else ""
        )

        identity = tuple(str(row.get(name, "")) for name in columns)
        if identity in seen:
            continue
        seen.add(identity)
        cleaned.append(row)

    return cleaned, output_columns


def clean_csv(input_path, output_path, reference_year=None):
    """Clean an input CSV and write a cleaned CSV to output_path."""
    with Path(input_path).open(newline="", encoding="utf-8-sig") as source_file:
        reader = csv.DictReader(source_file)
        if not reader.fieldnames:
            raise ValueError("Input CSV must have a header row")
        rows, columns = clean_rows(reader, reader.fieldnames, reference_year)

    with Path(output_path).open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", help="Path to the raw listings CSV")
    parser.add_argument("output_csv", help="Path for the cleaned listings CSV")
    parser.add_argument(
        "--reference-year",
        type=int,
        default=date.today().year,
        help="Year used to calculate vehicle_age (default: current year)",
    )
    args = parser.parse_args()
    count = clean_csv(args.input_csv, args.output_csv, args.reference_year)
    print(f"Wrote {count} cleaned listings to {args.output_csv}")


if __name__ == "__main__":
    main()
