"""
Run from project root:
    python3 scripts/compute_window.py
"""

import pandas as pd
import numpy as np

DATA_PATH = 'data/aruba/aruba.csv'

df = pd.read_csv(DATA_PATH, header=None, names=['date', 'time', 'sensor', 'state'])
df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'], format='mixed')
df = df.drop(columns=['date', 'time'])

df['hour_bin'] = df['timestamp'].dt.floor('h')
events_per_hour = df.groupby('hour_bin').size()

mean_eph   = events_per_hour.mean()
median_eph = events_per_hour.median()

print("=" * 55)
print("  CASAS Aruba — Events per Hour Statistics")
print("=" * 55)
print(f"  Total events      : {len(df):,}")
print(f"  Mean  events/hour : {mean_eph:.1f}")
print(f"  Median events/hour: {median_eph:.1f}")

print()
print("  Window size reasoning")
print("-" * 55)
for hours in [0.5, 1, 1.5, 2]:
    w = mean_eph * hours
    print(f"  {hours:.1f} hour(s) ≈ {w:.0f} events  →  W ≈ {int(round(w))}")

print()
target_low  = mean_eph * 1.0
target_high = mean_eph * 2.0
if target_low <= 64 <= target_high:
    print(f"  W=64 falls within the 1–2 hour activity window  ✓")
elif 64 < target_low:
    print(f"  W=64 is shorter than 1 hour — consider W=128")
else:
    print(f"  W=64 covers more than 2 hours — consider W=32")
print("=" * 55)