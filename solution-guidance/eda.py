import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../data/cs-train/ts-data/ts-all.csv", parse_dates=["date"])

plt.figure(figsize=(12, 4))
plt.plot(df["date"], df["revenue"])
plt.title("Daily revenue, all countries")
plt.xlabel("Date")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig("../reports/daily_revenue_all.png")
plt.show()
monthly = df.groupby("year_month")["revenue"].sum()

plt.figure(figsize=(12, 4))
monthly.plot(kind="bar")
plt.title("Monthly revenue, all countries")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.tight_layout()
plt.savefig("../reports/monthly_revenue_all.png")
plt.show()
s = df.set_index("date")
s = s[s.index >= "2017-11-28"]

prev30_revenue = s["revenue"].rolling(30).sum()
prev30_views = s["total_views"].rolling(30).sum()
next30_revenue = s["revenue"].rolling(30).sum().shift(-30)

test = pd.DataFrame({
    "prev30_revenue": prev30_revenue,
    "prev30_views": prev30_views,
    "next30_revenue": next30_revenue,
}).dropna()

print("Correlation, views (last 30 days) vs revenue (next 30 days):",
      round(test["prev30_views"].corr(test["next30_revenue"]), 2))
print("Correlation, revenue (last 30 days) vs revenue (next 30 days):",
      round(test["prev30_revenue"].corr(test["next30_revenue"]), 2))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(test["prev30_views"], test["next30_revenue"], s=8)
axes[0].set_title("Views, last 30 days vs revenue, next 30 days")
axes[0].set_xlabel("Views, last 30 days")
axes[0].set_ylabel("Revenue, next 30 days")
axes[1].scatter(test["prev30_revenue"], test["next30_revenue"], s=8)
axes[1].set_title("Revenue, last 30 days vs revenue, next 30 days")
axes[1].set_xlabel("Revenue, last 30 days")
axes[1].set_ylabel("Revenue, next 30 days")
plt.tight_layout()
plt.savefig("../reports/views_and_momentum.png")
plt.show()
