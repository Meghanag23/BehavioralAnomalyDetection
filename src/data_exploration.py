import pandas as pd
import numpy as np
from tokenizer import load_casas, add_temporal_features

def analyze_quiet_hours(df):
    events_per_hour = df.groupby('hour').size()
    mean = events_per_hour.mean()
    
    # quiet = hours with less than 20% of the mean activity
    quiet = events_per_hour[events_per_hour < mean * 0.20].index.tolist()
    
    print("=" * 55)
    print("  Events per Hour")
    print("=" * 55)
    for h, count in events_per_hour.sort_index().items():
        bar = '#' * int(count / 5000)
        print(f"  {h:02d}:00  {count:7,}  {bar}")
    print(f"\n  Mean events/hour : {mean:,.0f}")
    print(f"  Quiet hours (<20% of mean): {sorted(quiet)}")
    return sorted(quiet)


def analyze_daily_routine(df):
    df = df.copy()
    df['date'] = df['timestamp'].dt.date
    events_per_day = df.groupby('date').size()
    
    print("\n" + "=" * 55)
    print("  Daily Event Count (first 10 days)")
    print("=" * 55)
    for date, count in list(events_per_day.items())[:10]:
        print(f"  {date}  →  {count:,} events")
    
    print(f"\n  Total days in dataset : {len(events_per_day)}")
    print(f"  Mean events/day       : {events_per_day.mean():,.0f}")
    print(f"  Min events/day        : {events_per_day.min():,}")
    print(f"  Max events/day        : {events_per_day.max():,}")
    return events_per_day


def check_missing_days(df):
    df = df.copy()
    df['date'] = df['timestamp'].dt.date
    all_dates = pd.date_range(
        start=df['timestamp'].min().date(),
        end=df['timestamp'].max().date(),
        freq='D'
    ).date
    
    present = set(df['date'].unique())
    missing = [d for d in all_dates if d not in present]
    
    print("\n" + "=" * 55)
    print("  Missing Days Check")
    print("=" * 55)
    print(f"  Date range   : {min(all_dates)} → {max(all_dates)}")
    print(f"  Expected days: {len(all_dates)}")
    print(f"  Present days : {len(present)}")
    print(f"  Missing days : {len(missing)}")
    if missing:
        print(f"  Missing dates: {missing}")
    else:
        print("  No missing days — dataset is continuous ✓")
    return missing


def analyze_day_of_week_routine(df):
    days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    events_by_day = df.groupby('day_of_week').size()
    
    print("\n" + "=" * 55)
    print("  Events by Day of Week")
    print("=" * 55)
    for d, count in events_by_day.sort_index().items():
        bar = '#' * int(count / 10000)
        print(f"  {days[d]}  {count:8,}  {bar}")
    return events_by_day


if __name__ == "__main__":
    df = load_casas('data/aruba/aruba.csv')
    df = add_temporal_features(df)
    
    quiet_hours      = analyze_quiet_hours(df)
    events_per_day   = analyze_daily_routine(df)
    missing_days     = check_missing_days(df)
    events_by_dow    = analyze_day_of_week_routine(df)
    
    print("\n" + "=" * 55)
    print("  Summary for Anomaly Injection")
    print("=" * 55)
    print(f"  Quiet hours to use : {quiet_hours}")
    print(f"  Missing days       : {len(missing_days)}")
    print(f"  Dataset continuous : {'Yes' if not missing_days else 'No'}")