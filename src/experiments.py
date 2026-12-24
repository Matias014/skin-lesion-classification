import os
import csv
from datetime import datetime

COLUMNS = ["date", "model", "params", "val_acc", "val_macro_f1", "test_acc", "test_macro_f1", "notes"]


def log_run(path, **row):
    new_file = not os.path.exists(path)
    row.setdefault("date", datetime.now().strftime("%Y-%m-%d %H:%M"))
    for k, v in row.items():
        if isinstance(v, float):
            row[k] = round(v, 4)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
