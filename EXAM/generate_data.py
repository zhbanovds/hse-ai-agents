"""Generate a reproducible synthetic retail dataset."""

from pathlib import Path
import random
from datetime import date, timedelta

import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "sales.csv"


def generate_data() -> None:
    rng = random.Random(42)
    products = [
        (101, "Кроссовки беговые", "обувь", "Stride", 6500),
        (102, "Кеды", "обувь", "UrbanSport", 4200),
        (103, "Ботинки туристические", "обувь", "TrailFit", 8900),
        (201, "Футболка", "одежда", "Stride", 1800),
        (202, "Легинсы", "одежда", "UrbanSport", 3200),
        (203, "Куртка", "одежда", "TrailFit", 7500),
        (301, "Коврик для йоги", "инвентарь", "Flex", 1900),
        (302, "Гантели", "инвентарь", "PowerFit", 4200),
        (303, "Мяч", "инвентарь", "Stride", 1500),
        (401, "Велотренажёр", "тренажёры", "PowerFit", 32000),
        (402, "Беговая дорожка", "тренажёры", "Flex", 57000),
        (403, "Степпер", "тренажёры", "Flex", 9800),
    ]
    rows = []
    for _ in range(1000):
        product_id, name, category, brand, base_price = rng.choices(
            products, weights=[15, 12, 8, 18, 14, 9, 14, 10, 12, 3, 2, 4]
        )[0]
        quantity = rng.choices([0, 1, 2, 3, 4, 5], [2, 56, 24, 10, 5, 3])[0]
        price = round(base_price * rng.choice([0.8, 0.9, 1, 1, 1.05]))
        rows.append({
            "date": date(2025, 1, 1) + timedelta(days=rng.randrange(365)),
            "product_id": product_id, "product_name": name,
            "category": category, "brand": brand,
            "channel": rng.choice(["розница", "интернет-магазин", "маркетплейсы"]),
            "region": rng.choice(["Москва", "Санкт-Петербург", "Казань", "Екатеринбург", "Новосибирск"]),
            "quantity": quantity, "price": price, "revenue": quantity * price,
        })
    DATA_PATH.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).sort_values("date").to_csv(DATA_PATH, index=False)


if __name__ == "__main__":
    generate_data()
