"""Generate the bundled sample dataset (synthetic, deterministic).

Two related tables, written to ``data/sample/``:

* ``customers.csv`` - one row per customer (segment, country, signup date)
* ``orders.csv``    - one row per order line (date, region, category, units, price, discount, revenue)

The data is entirely synthetic (fixed RNG seed). The eval computes its ground truth
from these CSVs with pandas at run time, so no expected numbers are hard-coded anywhere.

    python scripts/gen_sample_data.py
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "sample"
SEED = 20261218

REGIONS = ["North", "South", "East", "West"]
SEGMENTS = ["Consumer", "SMB", "Enterprise"]
COUNTRIES = ["US", "UK", "DE", "IN", "BR"]
CATEGORIES = {  # category -> (base unit price, price spread)
    "Electronics": (420.0, 180.0),
    "Furniture": (260.0, 90.0),
    "Office Supplies": (18.0, 9.0),
    "Software": (120.0, 60.0),
}


def main() -> None:
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)

    customers = []
    for cid in range(1, 301):
        signup = date(2023, 1, 1) + timedelta(days=rng.randint(0, 700))
        customers.append(
            {
                "customer_id": cid,
                "segment": rng.choices(SEGMENTS, weights=[6, 3, 1])[0],
                "country": rng.choice(COUNTRIES),
                "signup_date": signup.isoformat(),
            }
        )
    with (OUT / "customers.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(customers[0]))
        writer.writeheader()
        writer.writerows(customers)

    orders = []
    start = date(2025, 1, 1)
    for oid in range(1, 2401):
        cust = rng.choice(customers)
        day = start + timedelta(days=rng.randint(0, 364))
        category = rng.choices(list(CATEGORIES), weights=[3, 2, 5, 2])[0]
        base, spread = CATEGORIES[category]
        # Mild seasonality: Q4 orders are larger.
        units = rng.randint(1, 8) + (2 if day.month >= 10 else 0)
        unit_price = round(max(1.0, rng.gauss(base, spread / 3)), 2)
        discount = rng.choice([0.0, 0.0, 0.0, 0.05, 0.1, 0.15, 0.2])
        if cust["segment"] == "Enterprise":
            discount = min(0.3, discount + 0.05)
        revenue = round(units * unit_price * (1 - discount), 2)
        orders.append(
            {
                "order_id": oid,
                "order_date": day.isoformat(),
                "customer_id": cust["customer_id"],
                "region": rng.choice(REGIONS),
                "product_category": category,
                "units": units,
                "unit_price": unit_price,
                "discount": discount,
                "revenue": revenue,
            }
        )
    with (OUT / "orders.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(orders[0]))
        writer.writeheader()
        writer.writerows(orders)

    print(f"wrote {len(customers)} customers and {len(orders)} orders to {OUT}")


if __name__ == "__main__":
    main()
