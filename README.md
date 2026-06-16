# inventory-segmentation
# Inventory Segmentation — ABC × XYZ + Safety Stock

Which products make the money, which ones can you actually plan for, and how much buffer stock does each really need? I ran the analysis on a year of real retail transactions to find out.

**Data:** [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) — a UK online gift retailer, ~541,000 transactions, Dec 2010–Dec 2011.
**Tools:** Python (pandas, numpy, matplotlib).

## What I did

1. **Cleaned** the raw data — parsed dates, split out returns (invoices starting with `C`), removed admin codes (postage, fees, bank charges), and dropped non-positive quantities/prices. Left with 527,789 clean line items across 3,912 products (£10.3M in sales).
2. **ABC analysis** — ranked products by revenue (the classic 80/20). 824 products (21%) drive 80% of sales.
3. **XYZ analysis** — measured how steady each product's weekly demand is using the coefficient of variation (CV = how bumpy demand is week to week). Counted weeks with no sales as zero demand, or variability gets understated.
4. **Safety stock** — sized buffer stock per segment with `SS = z·σ·√L` (z = 1.645 for 95% service, 2-week lead time).

## Key finding

Only **11** of the 824 top products had demand steady enough to forecast reliably. **539** were high-value *but* unpredictable (the "AZ" box) — £4.76M, 46% of revenue, in the hardest quadrant to plan.

Because buffer stock scales with variability rather than revenue, an erratic top product needs about **3× the safety stock** of a steady one to hit the same 95% in-stock target.

![segmentation](segmentation.png)

## Run it

```bash
pip install pandas numpy openpyxl matplotlib
curl -L -o online_retail.zip https://archive.ics.uci.edu/static/public/352/online+retail.zip
unzip online_retail.zip
python inventory_segmentation.py
```
