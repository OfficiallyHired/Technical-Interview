"""Tiny markdown-table renderer (avoids adding a tabulate dependency)."""
import pandas as pd


def table(df: pd.DataFrame, cols=None, rename=None, floatfmt="{:.4g}") -> str:
    d = df[cols] if cols else df
    if rename:
        d = d.rename(columns=rename)
    def fmt(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return "—"
        if isinstance(v, float):
            return floatfmt.format(v)
        return str(v).replace("|", "\\|").replace("\n", " ")
    head = "| " + " | ".join(d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])
