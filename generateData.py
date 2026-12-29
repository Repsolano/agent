import csv, sys, random
from datetime import date, timedelta
from pathlib import Path
import numpy as np

seed = int(sys.argv[1]) if len(sys.argv) > 1 else random.randrange(10000)
rng = np.random.default_rng(seed)
folder = Path(__file__).parent / "data"
folder.mkdir(exist_ok=True)

items = ["Indomie Goreng", "Beras 5kg", "Minyak Goreng 1L"]
# Always include one low-stock and one well-stocked item
cover_days = rng.permutation([rng.uniform(3, 10), rng.uniform(20, 40), rng.uniform(3, 40)])

sales_rows, stock_rows = [], []
for item, cover in zip(items, cover_days):
    base, weekend, trend = rng.uniform(3, 15), rng.uniform(1.0, 1.6), rng.uniform(-0.2, 0.4)
    sold = []
    for i in range(180):
        day = date.today() - timedelta(days=180 - i)
        demand = base * (1 + trend * i / 180) * (weekend if day.weekday() >= 5 else 1)
        if rng.random() < 0.03:  # occasional promo spike
            demand *= 2
        sold.append(int(rng.poisson(demand)))
        sales_rows.append([day.isoformat(), item, sold[-1]])
    stock_rows.append([item, sum(sold[-30:]), int(cover * np.mean(sold[-30:]))])

def save(name, header, rows):
    with open(folder / name, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)

save("sales_daily.csv", ["date", "item", "qty"], sales_rows)
save("inventory.csv", ["item", "sold_last_30d", "stock"], stock_rows)
print(f"Data created with seed {seed}")