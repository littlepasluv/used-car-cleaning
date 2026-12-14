import csv
import tempfile
import unittest
from pathlib import Path

from used_car_cleaning import clean_csv, clean_rows


class CleanRowsTests(unittest.TestCase):
    def test_normalizes_and_engineers_features(self):
        source = [
            {
                " Year ": "2018",
                "Price": "₹ 5,00,000",
                "KM Driven": "42,000 km",
                "Mileage": "20.4 kmpl",
                "Fuel Type": "Petrol",
            }
        ]
        rows, columns = clean_rows(source, source[0].keys(), reference_year=2024)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["year"], 2018)
        self.assertEqual(rows[0]["selling_price"], 500000.0)
        self.assertEqual(rows[0]["km_driven"], 42000.0)
        self.assertEqual(rows[0]["fuel_type"], "Petrol")
        self.assertEqual(rows[0]["vehicle_age"], 6)
        self.assertEqual(rows[0]["price_per_km"], 11.9)
        self.assertIn("price_per_km", columns)

    def test_drops_invalid_required_values_and_duplicates(self):
        rows = [
            {"year": "2025", "selling_price": "1000"},
            {"year": "2019", "selling_price": "0"},
            {"year": "2019", "selling_price": "5000"},
            {"year": "2019", "selling_price": "5000"},
        ]
        cleaned, _ = clean_rows(rows, rows[0].keys(), reference_year=2024)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["vehicle_age"], 5)
        self.assertEqual(cleaned[0]["price_per_km"], "")

    def test_requires_year_and_price(self):
        with self.assertRaisesRegex(ValueError, "year and selling_price"):
            clean_rows([{"year": "2020"}], ["year"], reference_year=2024)

    def test_blanks_invalid_optional_measurements(self):
        source = [
            {
                "year": "2020",
                "selling_price": "10000",
                "km_driven": "-1 km",
                "mileage": "unknown",
                "engine": "0 cc",
            }
        ]
        rows, _ = clean_rows(source, source[0].keys(), reference_year=2024)

        self.assertEqual(rows[0]["km_driven"], "")
        self.assertEqual(rows[0]["mileage"], "")
        self.assertEqual(rows[0]["engine"], "")
        self.assertEqual(rows[0]["price_per_km"], "")

    def test_writes_clean_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "raw.csv"
            output_path = Path(directory) / "clean.csv"
            input_path.write_text(
                "year,price,km_driven\n2018,12000,30000\n", encoding="utf-8"
            )

            count = clean_csv(input_path, output_path, reference_year=2024)

            with output_path.open(newline="", encoding="utf-8") as output_file:
                result = next(csv.DictReader(output_file))
            self.assertEqual(count, 1)
            self.assertEqual(result["selling_price"], "12000.0")
            self.assertEqual(result["vehicle_age"], "6")
            self.assertEqual(result["price_per_km"], "0.4")


if __name__ == "__main__":
    unittest.main()
