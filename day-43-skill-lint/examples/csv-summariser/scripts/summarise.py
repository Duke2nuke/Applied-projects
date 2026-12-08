import csv
import sys

with open(sys.argv[1], newline="") as f:
    rows = list(csv.DictReader(f))
print(f"rows: {len(rows)}")
for col in rows[0]:
    print(f"{col}: {sum(1 for r in rows if r[col])} non-empty")
