"""Creates and executes notebooks/01_eda.ipynb (EDA only; no business logic)."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]

SETUP = """import pandas as pd, numpy as np, matplotlib.pyplot as plt
df = pd.read_parquet("../data/processed/features.parquet")
tickets = pd.read_parquet("../data/processed/tickets.parquet")
def bar(series, title, ylabel):
    series.plot.bar(figsize=(8, 3), title=title, ylabel=ylabel); plt.tight_layout(); plt.show()
"""
CHARTS = [
    (
        "Delay by weather",
        'bar(df.groupby("weather", observed=True).delay_min.mean(), "Mean delay by weather", "min")',
    ),
    (
        "Delay by traffic",
        'bar(df.groupby("traffic_density", observed=True).delay_min.mean().reindex(["Low","Medium","High","Jam"]), "Mean delay by traffic", "min")',
    ),
    (
        "Delay by city type",
        'bar(df.groupby("city_type", observed=True).delay_min.mean(), "Mean delay by city type", "min")',
    ),
    (
        "Festival effect",
        'bar(df.groupby("is_festival").delay_min.mean(), "Mean delay: festival vs not", "min")',
    ),
    (
        "Hour of day",
        'bar(df.groupby(df.hour.astype(int)).delay_min.mean(), "Mean delay by hour", "min")',
    ),
    (
        "Breach rate by zone (top 20 by volume)",
        'z = df.groupby("zone_id", observed=True).sla_breach.agg(["mean","size"]).nlargest(20, "size")\nbar(z["mean"].sort_values(), "Breach rate by zone", "rate")',
    ),
    (
        "Kitchen load vs delay",
        'bar(df.groupby(df.kitchen_load_30m.clip(upper=6)).delay_min.mean(), "Mean delay by orders in previous 30 min", "min")',
    ),
    (
        "Ticket intent mix (synthetic)",
        'bar(tickets.intent.value_counts(), "Tickets by intent", "count")',
    ),
    (
        "Delay distribution",
        'df.delay_min.plot.hist(bins=50, figsize=(8, 3), title="delay_min"); plt.axvline(10, c="red"); plt.show()',
    ),
    (
        "Distance vs delivery time",
        's = df.sample(3000, random_state=0)\nplt.figure(figsize=(8, 3)); plt.scatter(s.distance_km, s.actual_delivery_min, s=4, alpha=0.3); plt.xlabel("km"); plt.ylabel("min"); plt.show()',
    ),
]


def main() -> None:
    """Build, run and save the notebook."""
    notebook = nbformat.v4.new_notebook()
    cells = [nbformat.v4.new_markdown_cell("# OrderPulse EDA"), nbformat.v4.new_code_cell(SETUP)]
    for title, code in CHARTS:
        cells += [nbformat.v4.new_markdown_cell(f"## {title}"), nbformat.v4.new_code_cell(code)]
    notebook.cells = cells
    folder = ROOT / "notebooks"
    folder.mkdir(exist_ok=True)
    NotebookClient(notebook, timeout=300, resources={"metadata": {"path": str(folder)}}).execute()
    nbformat.write(notebook, folder / "01_eda.ipynb")


if __name__ == "__main__":
    main()
