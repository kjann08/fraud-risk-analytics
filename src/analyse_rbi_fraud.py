"""
Analyses RBI card and internet fraud reported by scheduled commercial banks.

Source files (Rajya Sabha replies, downloaded from data.gov.in):
  data/raw/rbi_state_fraud_2018_21.csv   state/UT-wise, 2018-19 to 2020-21
  data/raw/rbi_year_fraud_2019_22.csv    national, year-wise, 2019-20 to 2021-22

Amounts in the source files are read as Rs crore. Confirm this against the
Rajya Sabha answer before quoting rupee figures in an interview.

Outputs:
  data/processed/rbi_fraud.db              SQLite database, table state_fraud
  data/processed/powerbi_state_long.csv    long format for Power BI
  reports/state_summary.csv                one row per state, wide format
  reports/year_reconciliation.csv          state file totals vs year file
  reports/sql_results.txt                  output of sql/fraud_analysis.sql
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
PROC = Path("data/processed")
REPORTS = Path("reports")
SQL_FILE = Path("sql/fraud_analysis.sql")

for d in (PROC, REPORTS):
    d.mkdir(parents=True, exist_ok=True)

YEARS = ["2018_19", "2019_20", "2020_21"]
NAME_FIXES = {"Uttar pradesh": "Uttar Pradesh"}


def to_number(value):
    """Convert a source cell to float. 'NA' and blanks become NaN, not zero."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().replace(",", "")
    if text in {"", "NA", "-"}:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def load_state_file():
    raw = pd.read_csv(RAW / "rbi_state_fraud_2018_21.csv", dtype=str)
    raw.columns = [
        "sl_no", "state",
        "fraud_2018_19", "amt_2018_19",
        "fraud_2019_20", "amt_2019_20",
        "fraud_2020_21", "amt_2020_21",
    ]
    is_total = raw["state"].str.strip().eq("Grand Total")
    total_row = raw[is_total].copy()
    body = raw[~is_total].copy()
    body["state"] = body["state"].str.strip().replace(NAME_FIXES)
    for col in body.columns[2:]:
        body[col] = body[col].map(to_number)
    for col in total_row.columns[2:]:
        total_row[col] = total_row[col].map(to_number)
    return body.reset_index(drop=True), total_row


def load_year_file():
    raw = pd.read_csv(RAW / "rbi_year_fraud_2019_22.csv", dtype=str)
    raw.columns = ["fiscal_year", "frauds", "amount_crore"]
    raw["frauds"] = raw["frauds"].map(to_number)
    raw["amount_crore"] = raw["amount_crore"].map(to_number)
    return raw


def to_long(body):
    parts = []
    for y in YEARS:
        part = body[["state", f"fraud_{y}", f"amt_{y}"]].copy()
        part.columns = ["state", "frauds", "amount_crore"]
        part["fiscal_year"] = y.replace("_", "-")
        parts.append(part)
    long = pd.concat(parts, ignore_index=True)
    long["is_overseas"] = long["state"].eq("Overseas").astype(int)
    # Rs crore -> rupees, then divide by count
    long["avg_value_inr"] = (long["amount_crore"] * 1e7 / long["frauds"].replace(0, np.nan)).round(0)
    return long[["state", "fiscal_year", "frauds", "amount_crore", "avg_value_inr", "is_overseas"]]


def reconcile(body, total_row, year_file):
    rows = []
    for y in YEARS:
        fy = y.replace("_", "-")
        state_frauds = body[f"fraud_{y}"].sum()
        state_amount = body[f"amt_{y}"].sum()
        grand_frauds = total_row[f"fraud_{y}"].iloc[0]
        grand_amount = total_row[f"amt_{y}"].iloc[0]
        year_row = year_file[year_file["fiscal_year"] == fy]
        year_frauds = year_row["frauds"].iloc[0] if len(year_row) else np.nan
        year_amount = year_row["amount_crore"].iloc[0] if len(year_row) else np.nan
        rows.append({
            "fiscal_year": fy,
            "state_file_sum_frauds": state_frauds,
            "state_file_grand_total_frauds": grand_frauds,
            "year_file_frauds": year_frauds,
            "diff_frauds_state_vs_year": state_frauds - year_frauds if pd.notna(year_frauds) else np.nan,
            "state_file_sum_amount_crore": round(state_amount, 2),
            "year_file_amount_crore": year_amount,
            "diff_amount_state_vs_year": round(state_amount - year_amount, 2) if pd.notna(year_amount) else np.nan,
        })
    return pd.DataFrame(rows)


def state_summary(body):
    wide = body.copy()
    base = wide["fraud_2018_19"].replace(0, np.nan)
    wide["growth_frauds_pct_2018_21"] = ((wide["fraud_2020_21"] - wide["fraud_2018_19"]) / base * 100).round(1)
    amt_base = wide["amt_2018_19"].replace(0, np.nan)
    wide["growth_amount_pct_2018_21"] = ((wide["amt_2020_21"] - wide["amt_2018_19"]) / amt_base * 100).round(1)
    domestic = wide["state"] != "Overseas"
    wide["share_frauds_2020_21_pct"] = np.where(
        domestic, wide["fraud_2020_21"] / wide.loc[domestic, "fraud_2020_21"].sum() * 100, np.nan
    ).round(2)
    wide["rank_frauds_2020_21"] = wide["fraud_2020_21"].rank(ascending=False, method="min")
    wide["avg_value_2020_21_inr"] = (wide["amt_2020_21"] * 1e7 / wide["fraud_2020_21"].replace(0, np.nan)).round(0)
    return wide


def run_sql(conn):
    statements = [s.strip() for s in SQL_FILE.read_text().split(";") if s.strip()]
    sections = []
    for stmt in statements:
        body_lines = [ln for ln in stmt.splitlines() if not ln.strip().startswith("--")]
        if not body_lines or not any(k in " ".join(body_lines).upper() for k in ("SELECT", "WITH")):
            continue
        title = next((ln.strip("- ").strip() for ln in stmt.splitlines()
                      if ln.strip().startswith("-- Q")), "Query")
        result = pd.read_sql_query(stmt, conn)
        sections.append(f"## {title}\n{result.to_string(index=False)}\n")
    return "\n".join(sections)


def main():
    body, total_row = load_state_file()
    year_file = load_year_file()

    long = to_long(body)
    long.to_csv(PROC / "powerbi_state_long.csv", index=False)

    conn = sqlite3.connect(PROC / "rbi_fraud.db")
    long.to_sql("state_fraud", conn, if_exists="replace", index=False)

    recon = reconcile(body, total_row, year_file)
    recon.to_csv(REPORTS / "year_reconciliation.csv", index=False)

    summary = state_summary(body)
    summary.to_csv(REPORTS / "state_summary.csv", index=False)

    sql_output = run_sql(conn)
    (REPORTS / "sql_results.txt").write_text(sql_output)
    conn.close()

    print("=== Reconciliation: state file vs year file ===")
    print(recon.to_string(index=False))
    print("\n=== Grand total row in state file ===")
    print(total_row.to_string(index=False))
    print("\n=== SQL results ===")
    print(sql_output)
    print("Wrote data/processed/rbi_fraud.db, powerbi_state_long.csv, reports/*.csv, reports/sql_results.txt")


if __name__ == "__main__":
    main()
