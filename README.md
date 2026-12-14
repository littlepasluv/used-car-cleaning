# Used-car listing cleaning

This repository provides a dependency-free CSV cleaning pipeline for used-car
listings. It normalizes column names, accepts `price` as an alias for
`selling_price` and `km` as an alias for `km_driven`, parses numeric values
from fields with units or thousands separators, removes duplicate listings and
rows without a plausible year or positive selling price, and adds
`vehicle_age` and `price_per_km`.

Optional numeric fields (`km_driven`, `mileage`, `engine`, `max_power`, and
`seats`) are converted to numbers when possible; missing or non-positive
values are left blank. Other columns, such as fuel type and transmission, are
preserved. The input must include `year` and either `selling_price` or `price`.

Run the cleaner with:

```sh
python used_car_cleaning.py raw_listings.csv cleaned_listings.csv --reference-year 2024
```

The reference year defaults to the current year. Run the tests with:

```sh
python -m unittest discover -s tests
```
