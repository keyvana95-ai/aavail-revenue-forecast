import matplotlib.pyplot as plt
from cslib import fetch_data

df = fetch_data("../data/cs-train")

print("First invoice date:", df['invoice_date'].min())
print("Last invoice date: ", df['invoice_date'].max())

neg_rows = df[df['price'] < 0]
print(f"Negative price rows: {len(neg_rows)} out of {len(df)}")
print(neg_rows[['invoice_date', 'invoice', 'country', 'price']].sort_values('price').head(10))
by_country = df.groupby("country")["price"].sum().sort_values(ascending=False)
total = by_country.sum()

print("\nRevenue by country (top 10):")
print(by_country.head(10))

print("\nNumber of countries:", len(by_country))
print(f"Top 10 share of revenue: {by_country.head(10).sum() / total:.1%}")
print(f"UK share of revenue: {by_country['United Kingdom'] / total:.1%}")
print("\nAll country names:")
print(by_country.index.tolist())

plt.figure(figsize=(10, 5))
by_country.head(10).sort_values().plot(kind="barh")
plt.title("Revenue by country, top 10 (Nov 2017 - Jul 2019)")
plt.xlabel("Revenue")
plt.ylabel("Country")
plt.tight_layout()
plt.savefig("../reports/revenue_by_country.png")
plt.show()
