import pandas as pd

df = pd.read_csv("fare_prices.csv", parse_dates=["query_date", "departure_date"])
df = df[df["source"] == "fastflights"]
df = df[df["airline"].isin({"AA", "DL", "UA", "WN", "F9", "B6", "AS", "NK", "SY", "HA"})]
m = df.groupby(["route", "departure_date", "days_until_departure"])["price"].min().unstack()

pairs = m[[21, 20]].dropna()
pairs["pct_change"] = (pairs[20] / pairs[21] - 1) * 100
print(pairs.round(1).to_string())
print(f"\nflights: {len(pairs)} | rose: {(pairs['pct_change'] > 0).sum()} | "
      f"fell: {(pairs['pct_change'] < 0).sum()} | median change: {pairs['pct_change'].median():.1f}%")