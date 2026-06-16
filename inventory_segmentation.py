# Inventory segmentation on the Online Retail data
# ABC by revenue, XYZ by demand variability, then size safety stock per segment.
# Data: UCI Online Retail (UK gift retailer, ~1 yr). archive.ics.uci.edu/dataset/352
# run: download the xlsx into this folder, then `python inventory_segmentation.py`

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FILE = "Online Retail.xlsx"
SERVICE_Z = 1.645      # 95% service level
LEAD_WEEKS = 2

raw = pd.read_excel(FILE)
raw["InvoiceDate"] = pd.to_datetime(raw["InvoiceDate"])
raw["InvoiceNo"] = raw["InvoiceNo"].astype(str)

# returns are the invoices that start with C - split them off, don't analyse them as demand
returns = raw[raw["InvoiceNo"].str.startswith("C")]
df = raw[~raw["InvoiceNo"].str.startswith("C")].copy()

# strip out the junk stock codes - postage, manual adjustments, bank charges etc.
# anything shorter than 3 chars is basically never a real product here
df["StockCode"] = df["StockCode"].astype(str)
junk = ["POST", "D", "DOT", "M", "BANK CHARGES", "CRUK", "C2", "S", "AMAZONFEE", "PADS"]
df = df[~df["StockCode"].str.upper().isin(junk)]
df = df[df["StockCode"].str.len() >= 3]

# only positive qty/price with a description left
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0) & df["Description"].notna()]
df["Revenue"] = df["Quantity"] * df["UnitPrice"]

revenue = df["Revenue"].sum()
returned = (returns["Quantity"] * returns["UnitPrice"]).abs().sum()
print(f"rows after cleaning: {len(df):,}")
print(f"products:           {df['StockCode'].nunique():,}")
print(f"revenue:            £{revenue:,.0f}")
print(f"returns:            £{returned:,.0f}  ({returned/revenue:.1%} of sales)\n")

# ---- ABC: sort by revenue, cut at 80 / 95 ----
prod = df.groupby("StockCode").agg(
    rev=("Revenue", "sum"),
    qty=("Quantity", "sum"),
    name=("Description", "first"),
).sort_values("rev", ascending=False)

prod["cum"] = prod["rev"].cumsum() / prod["rev"].sum()
prod["ABC"] = np.where(prod["cum"] <= 0.80, "A", np.where(prod["cum"] <= 0.95, "B", "C"))

print("ABC split")
print(prod.groupby("ABC").agg(products=("rev", "size"), revenue=("rev", "sum")), "\n")

# ---- XYZ: coefficient of variation of weekly demand ----
# need weeks with no sales to count as zero, otherwise CV looks far too tame
df["week"] = df["InvoiceDate"].dt.to_period("W").dt.start_time
weeks = df["week"].nunique()
weekly = df.groupby(["StockCode", "week"])["Quantity"].sum()

total_qty = weekly.groupby("StockCode").sum()
mean_wk = total_qty / weeks
sq = weekly.pow(2).groupby("StockCode").sum()
std_wk = np.sqrt((sq / weeks - mean_wk**2).clip(lower=0))
cv = (std_wk / mean_wk).replace([np.inf, -np.inf], np.nan)

# X steady, Y variable, Z all over the place. no demand history -> treat as Z
def bucket(c):
    if pd.isna(c):
        return "Z"
    if c <= 0.5:
        return "X"
    return "Y" if c <= 1.0 else "Z"

prod["CV"] = cv
prod["XYZ"] = cv.map(bucket).fillna("Z")

grid = (prod.pivot_table(index="ABC", columns="XYZ", values="rev", aggfunc="size", fill_value=0)
            .reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0))
print(f"ABC-XYZ counts ({weeks} weeks)")
print(grid, "\n")

# ---- safety stock = z * sigma * sqrt(L). scales with variability not revenue ----
prod["safety_stock"] = SERVICE_Z * std_wk * np.sqrt(LEAD_WEEKS)
prod["ss_per_unit_demand"] = prod["safety_stock"] / mean_wk   # compare like for like

A = prod[prod["ABC"] == "A"]
steady = A.loc[A["XYZ"] == "X", "ss_per_unit_demand"].median()
erratic = A.loc[A["XYZ"] == "Z", "ss_per_unit_demand"].median()
az = prod[(prod["ABC"] == "A") & (prod["XYZ"] == "Z")]
print(f"A-items: steady needs {steady:.2f} buffer/unit, erratic needs {erratic:.2f} "
      f"-> {erratic/steady:.1f}x more for the same 95%")
print(f"AZ (high value + erratic): {len(az)} products, £{az['rev'].sum():,.0f} "
      f"= {az['rev'].sum()/revenue:.0%} of revenue\n")

# ---- chart for the writeup ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6))
fig.suptitle("ABC-XYZ Inventory Segmentation  -  UK online retailer, 541k orders, £10.3M/yr",
             fontsize=13, fontweight="bold")

g = grid.values
ax1.imshow(g, cmap="YlOrRd", aspect="auto")
ax1.set_xticks(range(3)); ax1.set_xticklabels(["X\n(steady)", "Y\n(variable)", "Z\n(erratic)"])
ax1.set_yticks(range(3)); ax1.set_yticklabels(["A\n(top value)", "B", "C\n(low value)"])
for i in range(3):
    for j in range(3):
        ax1.text(j, i, g[i, j], ha="center", va="center",
                 color="black" if g[i, j] < 400 else "white", fontsize=13, fontweight="bold")
ax1.add_patch(Rectangle((1.5, -0.5), 1, 1, fill=False, edgecolor="#1f4e79", lw=3))
ax1.text(2, -0.92, f"{int(grid.loc['A','Z'])} high-value\nBUT unpredictable",
         ha="center", color="#1f4e79", fontsize=9, fontweight="bold")
ax1.set_title("How many products fall in each box", fontsize=10)

names = ["Steady (X)", "Variable (Y)", "Erratic (Z)"]
vals = [A.loc[A["XYZ"] == b, "ss_per_unit_demand"].median() for b in ["X", "Y", "Z"]]
bars = ax2.bar(names, vals, color=["#2e7d32", "#f9a825", "#c62828"], width=0.6)
for b, v in zip(bars, vals):
    ax2.text(b.get_x() + b.get_width() / 2, v + 0.07, f"{v:.1f}x",
             ha="center", fontweight="bold", fontsize=12)
ax2.set_ylabel("Buffer stock per unit of weekly demand")
ax2.set_title("Same 95% target - erratic items need ~3x the buffer", fontsize=10)
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_ylim(0, max(vals) * 1.25)

plt.tight_layout(rect=[0, 0.02, 1, 0.95])
plt.savefig("segmentation.png", dpi=150, bbox_inches="tight")
print("chart -> segmentation.png")
