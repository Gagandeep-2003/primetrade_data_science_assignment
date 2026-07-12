#!/usr/bin/env python3
"""Trader performance vs. Bitcoin market sentiment.

The script expects both CSV files inside ``data/`` and writes charts, tables,
and a short markdown report to ``outputs/``.

Run from the project folder with:
    python primetrade_sentiment_analysis.py
"""

from __future__ import annotations

import json
import logging
import math
import re
import warnings
from pathlib import Path
from typing import Any, Iterable

import matplotlib
matplotlib.use("Agg")  # Safe for headless execution.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


# --- Project settings ---------------------------------------------------------

# Paths are relative to this file, so the project can be moved without edits.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
FEAR_GREED_PATH = DATA_DIR / "fear_greed_index.csv"
TRADES_PATH = DATA_DIR / "historical_data.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Avoid ranking accounts based on only a handful of trades.
MIN_TRADES_PER_ACCOUNT_REGIME = 10

# For the consistency check, require activity and positive PnL in both regimes.
MIN_TRADES_FOR_CONSISTENCY = 10

# Standard 5% significance level.
ALPHA = 0.05

# Extreme PnL values can visually dominate distribution charts. The full data is
# always used in calculations; only the violin/box display is clipped to these
# quantiles for readability.
PNL_PLOT_LOWER_QUANTILE = 0.01
PNL_PLOT_UPPER_QUANTILE = 0.99

# Shared plotting settings.
FIGSIZE = (11, 6)
DPI = 160
SENTIMENT_ORDER = [
    "Extreme Fear",
    "Fear",
    "Neutral",
    "Greed",
    "Extreme Greed",
]

# Collapse the five labels when a direct Fear vs. Greed comparison is useful.
BROAD_REGIME_MAP = {
    "Extreme Fear": "Fear",
    "Fear": "Fear",
    "Neutral": "Neutral",
    "Greed": "Greed",
    "Extreme Greed": "Greed",
}

# These columns should be numeric, although CSV exports sometimes store them as text.
TRADE_NUMERIC_COLUMNS = [
    "Execution Price",
    "Size Tokens",
    "Size USD",
    "Start Position",
    "Closed PnL",
    "Fee",
    "Timestamp",
]

# Kept fixed in case sampling or bootstrapping is added later.
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# --- Small helper functions --------------------------------------------------

def configure_logging() -> None:
    """Keep the console output readable while the script runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def ensure_directories() -> None:
    """Create the input/output folders when needed."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def validate_input_files() -> None:
    """Stop early if one of the input files is missing."""
    missing = [p for p in (FEAR_GREED_PATH, TRADES_PATH) if not p.exists()]
    if missing:
        formatted = "\n".join(f"  - {p}" for p in missing)
        raise FileNotFoundError(
            "Missing required input file(s):\n"
            f"{formatted}\n\n"
            "Place the CSVs in the data/ directory or edit the paths in the "
            "CONFIGURATION section at the top of this script."
        )


def print_dataset_audit(df: pd.DataFrame, name: str) -> None:
    """Print the basic checks I normally do before touching a dataset."""
    separator = "=" * 88
    print(f"\n{separator}\n{name.upper()} DATASET AUDIT\n{separator}")
    print(f"Shape: {df.shape}")
    print("\nDtypes:")
    print(df.dtypes.to_string())
    print("\nHead:")
    print(df.head().to_string())

    missing = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
        }
    ).sort_values(["missing_count", "missing_pct"], ascending=False)
    print("\nMissing-value summary:")
    print(missing.to_string())


def clean_numeric_series(series: pd.Series) -> pd.Series:
    """
    Convert a potentially messy numeric column to float.

    Handles commas, currency symbols, whitespace, parentheses used for negative
    numbers, and common null tokens. Unparseable values become NaN.
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
        .str.replace(",", "", regex=False)
        .str.replace(r"[$€£₹]", "", regex=True)
        .replace(
            {
                "": pd.NA,
                "nan": pd.NA,
                "None": pd.NA,
                "null": pd.NA,
                "N/A": pd.NA,
                "NA": pd.NA,
                "-": pd.NA,
            }
        )
    )
    return pd.to_numeric(cleaned, errors="coerce")


def standardize_sentiment_label(value: Any) -> Any:
    """Clean up small formatting differences in sentiment labels."""
    if pd.isna(value):
        return pd.NA
    text = re.sub(r"\s+", " ", str(value).strip()).title()
    aliases = {
        "Extremefear": "Extreme Fear",
        "Extremegreed": "Extreme Greed",
    }
    text = aliases.get(text.replace(" ", ""), text)
    return text


def safe_divide(numerator: Any, denominator: Any) -> float:
    """Divide safely and return NaN for zero or missing denominators."""
    try:
        if pd.isna(denominator) or float(denominator) == 0:
            return np.nan
        result = float(numerator) / float(denominator)
        return result if np.isfinite(result) else np.nan
    except (TypeError, ValueError, ZeroDivisionError):
        return np.nan


def fmt_number(value: Any, decimals: int = 2) -> str:
    """Format a number for the markdown report."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):,.{decimals}f}"


def fmt_pct(value: Any, decimals: int = 1) -> str:
    """Format a decimal as a percentage."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value) * 100:.{decimals}f}%"


def significance_text(p_value: Any, alpha: float = ALPHA) -> str:
    """Turn a p-value into a readable phrase."""
    if p_value is None or pd.isna(p_value):
        return "could not be evaluated"
    return "statistically significant" if p_value < alpha else "not statistically significant"


def ordered_sentiment_categories(series: pd.Series) -> pd.Categorical:
    """Keep sentiment classes in their natural Fear-to-Greed order."""
    observed = [x for x in series.dropna().unique() if x not in SENTIMENT_ORDER]
    categories = SENTIMENT_ORDER + sorted(observed)
    return pd.Categorical(series, categories=categories, ordered=True)


def save_table(df: pd.DataFrame, filename: str, index: bool = False) -> None:
    """Write one result table to outputs/."""
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=index)
    logging.info("Saved table: %s", path)


def save_current_figure(filename: str) -> None:
    """Save the current chart and close it so figures do not pile up."""
    path = OUTPUT_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    logging.info("Saved chart: %s", path)


# --- Load and clean the two datasets ----------------------------------------

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the two source CSV files."""
    sentiment = pd.read_csv(FEAR_GREED_PATH, low_memory=False)
    trades = pd.read_csv(TRADES_PATH, low_memory=False)
    return sentiment, trades


def prepare_sentiment_data(sentiment_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the daily Fear & Greed data."""
    sentiment = sentiment_raw.copy()

    required = {"value", "classification", "date"}
    missing = required - set(sentiment.columns)
    if missing:
        raise ValueError(f"Sentiment CSV is missing required columns: {sorted(missing)}")

    sentiment["value"] = clean_numeric_series(sentiment["value"])
    sentiment["classification"] = sentiment["classification"].map(
        standardize_sentiment_label
    )
    sentiment["date"] = pd.to_datetime(
        sentiment["date"], format="%Y-%m-%d", errors="coerce"
    ).dt.normalize()

    if "timestamp" in sentiment.columns:
        sentiment["timestamp"] = clean_numeric_series(sentiment["timestamp"])

    invalid_dates = sentiment["date"].isna().sum()
    invalid_values = sentiment["value"].isna().sum()
    if invalid_dates:
        logging.warning("Dropping %d sentiment rows with invalid dates.", invalid_dates)
    if invalid_values:
        logging.warning("Dropping %d sentiment rows with invalid values.", invalid_values)

    sentiment = sentiment.dropna(subset=["date", "value", "classification"]).copy()
    sentiment = sentiment[sentiment["value"].between(0, 100, inclusive="both")].copy()

    # The index should have one row per day. If not, collapse duplicate dates.
    duplicate_days = int(sentiment.duplicated("date", keep=False).sum())
    if duplicate_days:
        logging.warning(
            "Found %d rows on duplicated sentiment dates; aggregating by date.",
            duplicate_days,
        )

        def mode_or_first(s: pd.Series) -> Any:
            mode = s.mode(dropna=True)
            return mode.iloc[0] if not mode.empty else s.iloc[0]

        sentiment = (
            sentiment.groupby("date", as_index=False)
            .agg(value=("value", "mean"), classification=("classification", mode_or_first))
        )

    sentiment["classification"] = ordered_sentiment_categories(
        sentiment["classification"]
    )
    return sentiment.sort_values("date").reset_index(drop=True)


def prepare_trade_data(trades_raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the trade data and create the fields used later."""
    trades = trades_raw.copy()

    required = {"Account", "Coin", "Side", "Timestamp IST", "Closed PnL", "Size USD"}
    missing = required - set(trades.columns)
    if missing:
        raise ValueError(f"Trade CSV is missing required columns: {sorted(missing)}")

    # Parse the documented format first, then fall back for any odd rows.
    parsed = pd.to_datetime(
        trades["Timestamp IST"],
        format="%d-%m-%Y %H:%M",
        errors="coerce",
    )
    failed_mask = parsed.isna() & trades["Timestamp IST"].notna()
    if failed_mask.any():
        logging.warning(
            "%d Timestamp IST values did not match DD-MM-YYYY HH:MM; "
            "attempting day-first fallback parsing.",
            int(failed_mask.sum()),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            parsed.loc[failed_mask] = pd.to_datetime(
                trades.loc[failed_mask, "Timestamp IST"],
                dayfirst=True,
                errors="coerce",
            )

    trades["trade_datetime_ist"] = parsed
    trades["date"] = trades["trade_datetime_ist"].dt.normalize()

    # Convert the exported numeric fields. Bad values become NaN and are reported.
    for col in TRADE_NUMERIC_COLUMNS:
        if col in trades.columns:
            before_non_null = trades[col].notna().sum()
            trades[col] = clean_numeric_series(trades[col])
            converted_non_null = trades[col].notna().sum()
            newly_invalid = max(0, before_non_null - converted_non_null)
            if newly_invalid:
                logging.warning(
                    "Column '%s': %d values became NaN during numeric coercion.",
                    col,
                    newly_invalid,
                )

    # Basic cleanup for fields used in grouping.
    trades["Account"] = trades["Account"].astype("string").str.strip()
    trades["Coin"] = trades["Coin"].astype("string").str.strip().str.upper()
    trades["Side"] = trades["Side"].astype("string").str.strip().str.upper()
    if "Direction" in trades.columns:
        trades["Direction"] = trades["Direction"].astype("string").str.strip()

    # A few fields that are used repeatedly below.
    trades["is_win"] = np.where(
        trades["Closed PnL"].notna(), (trades["Closed PnL"] > 0).astype(float), np.nan
    )
    trades["net_pnl_after_fee"] = trades["Closed PnL"] - trades.get("Fee", 0).fillna(0)

    # True leverage is not available because account equity/margin is missing.
    # This is only a position-size proxy, not actual leverage.
    if "Start Position" in trades.columns:
        denominator = trades["Start Position"].abs().replace(0, np.nan)
        trades["position_size_multiple"] = trades["Size USD"].abs() / denominator
        # Near-zero starting positions can create infinite ratios.
        trades["position_size_multiple"] = trades["position_size_multiple"].replace(
            [np.inf, -np.inf], np.nan
        )
    else:
        trades["position_size_multiple"] = np.nan

    invalid_trade_dates = int(trades["date"].isna().sum())
    if invalid_trade_dates:
        logging.warning(
            "%d trade rows have invalid/missing Timestamp IST and cannot be merged.",
            invalid_trade_dates,
        )

    return trades


def merge_datasets(trades: pd.DataFrame, sentiment: pd.DataFrame) -> pd.DataFrame:
    """Join each trade to the sentiment recorded on the same date."""
    sentiment_for_merge = sentiment[["date", "value", "classification"]].copy()
    merged = trades.merge(
        sentiment_for_merge,
        on="date",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    merge_counts = merged["_merge"].value_counts(dropna=False)
    logging.info("Merge result:\n%s", merge_counts.to_string())
    unmatched = int((merged["_merge"] != "both").sum())
    if unmatched:
        logging.warning(
            "%d trades have no matching sentiment date and are excluded from "
            "sentiment-specific analyses.",
            unmatched,
        )

    merged = merged.drop(columns="_merge")
    merged["classification"] = ordered_sentiment_categories(merged["classification"])
    merged["broad_regime"] = merged["classification"].astype("string").map(BROAD_REGIME_MAP)
    return merged


# --- Summary tables used in the analysis ------------------------------------

def compute_overall_stats(merged: pd.DataFrame) -> dict[str, Any]:
    """Calculate the headline dataset statistics."""
    valid_dates = merged["trade_datetime_ist"].dropna()
    return {
        "total_trades": int(len(merged)),
        "matched_sentiment_trades": int(merged["classification"].notna().sum()),
        "unique_accounts": int(merged["Account"].nunique(dropna=True)),
        "unique_coins": int(merged["Coin"].nunique(dropna=True)),
        "date_min": valid_dates.min().isoformat() if not valid_dates.empty else None,
        "date_max": valid_dates.max().isoformat() if not valid_dates.empty else None,
        "total_closed_pnl": float(merged["Closed PnL"].sum(min_count=1)),
        "average_closed_pnl": float(merged["Closed PnL"].mean()),
        "median_closed_pnl": float(merged["Closed PnL"].median()),
        "total_fees": float(merged["Fee"].sum(min_count=1)) if "Fee" in merged else np.nan,
        "overall_win_rate": float(merged["is_win"].mean()),
        "total_size_usd": float(merged["Size USD"].abs().sum(min_count=1)),
    }


def sentiment_performance_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Summarise performance for each sentiment class."""
    df = merged.dropna(subset=["classification"]).copy()
    result = (
        df.groupby("classification", observed=True)
        .agg(
            trades=("Closed PnL", "size"),
            accounts=("Account", "nunique"),
            total_pnl=("Closed PnL", "sum"),
            average_pnl=("Closed PnL", "mean"),
            median_pnl=("Closed PnL", "median"),
            pnl_std=("Closed PnL", "std"),
            win_rate=("is_win", "mean"),
            average_size_usd=("Size USD", lambda s: s.abs().mean()),
            median_size_usd=("Size USD", lambda s: s.abs().median()),
            total_size_usd=("Size USD", lambda s: s.abs().sum()),
            average_position_size_multiple=("position_size_multiple", "mean"),
            median_position_size_multiple=("position_size_multiple", "median"),
            total_fees=("Fee", "sum"),
        )
        .reset_index()
    )
    result["pnl_per_1k_notional"] = (
        result["total_pnl"] / result["total_size_usd"] * 1000
    )
    return result


def side_regime_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Compare BUY and SELL trades across broad sentiment regimes."""
    df = merged.dropna(subset=["broad_regime", "Side"]).copy()
    return (
        df.groupby(["broad_regime", "Side"], observed=True)
        .agg(
            trades=("Closed PnL", "size"),
            total_pnl=("Closed PnL", "sum"),
            average_pnl=("Closed PnL", "mean"),
            median_pnl=("Closed PnL", "median"),
            win_rate=("is_win", "mean"),
            average_size_usd=("Size USD", lambda s: s.abs().mean()),
            total_size_usd=("Size USD", lambda s: s.abs().sum()),
            average_position_size_multiple=("position_size_multiple", "mean"),
        )
        .reset_index()
    )


def account_regime_analysis(merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Produce account-by-regime metrics, eligible rankings, and consistently
    profitable trader candidates.
    """
    df = merged[merged["broad_regime"].isin(["Fear", "Greed"])].copy()
    account_regime = (
        df.groupby(["Account", "broad_regime"], observed=True)
        .agg(
            trades=("Closed PnL", "size"),
            total_pnl=("Closed PnL", "sum"),
            average_pnl=("Closed PnL", "mean"),
            median_pnl=("Closed PnL", "median"),
            win_rate=("is_win", "mean"),
            total_size_usd=("Size USD", lambda s: s.abs().sum()),
            average_size_usd=("Size USD", lambda s: s.abs().mean()),
            average_position_size_multiple=("position_size_multiple", "mean"),
        )
        .reset_index()
    )
    account_regime["pnl_per_1k_notional"] = (
        account_regime["total_pnl"] / account_regime["total_size_usd"] * 1000
    )

    eligible_rankings = account_regime[
        account_regime["trades"] >= MIN_TRADES_PER_ACCOUNT_REGIME
    ].copy()
    eligible_rankings["rank_by_total_pnl"] = eligible_rankings.groupby(
        "broad_regime"
    )["total_pnl"].rank(method="dense", ascending=False)
    eligible_rankings["rank_by_pnl_efficiency"] = eligible_rankings.groupby(
        "broad_regime"
    )["pnl_per_1k_notional"].rank(method="dense", ascending=False)
    eligible_rankings = eligible_rankings.sort_values(
        ["broad_regime", "rank_by_total_pnl", "rank_by_pnl_efficiency"]
    )

    # Keep accounts that were active and profitable in both Fear and Greed.
    wide = account_regime.pivot(index="Account", columns="broad_regime")
    consistent_rows: list[dict[str, Any]] = []
    for account in wide.index:
        try:
            fear_trades = wide.loc[account, ("trades", "Fear")]
            greed_trades = wide.loc[account, ("trades", "Greed")]
            fear_pnl = wide.loc[account, ("total_pnl", "Fear")]
            greed_pnl = wide.loc[account, ("total_pnl", "Greed")]
            fear_win = wide.loc[account, ("win_rate", "Fear")]
            greed_win = wide.loc[account, ("win_rate", "Greed")]
        except KeyError:
            continue

        if (
            pd.notna(fear_trades)
            and pd.notna(greed_trades)
            and fear_trades >= MIN_TRADES_FOR_CONSISTENCY
            and greed_trades >= MIN_TRADES_FOR_CONSISTENCY
            and fear_pnl > 0
            and greed_pnl > 0
        ):
            consistent_rows.append(
                {
                    "Account": account,
                    "fear_trades": fear_trades,
                    "greed_trades": greed_trades,
                    "fear_total_pnl": fear_pnl,
                    "greed_total_pnl": greed_pnl,
                    "combined_total_pnl": fear_pnl + greed_pnl,
                    "fear_win_rate": fear_win,
                    "greed_win_rate": greed_win,
                    "minimum_regime_win_rate": min(fear_win, greed_win),
                }
            )

    consistent = pd.DataFrame(consistent_rows)
    if not consistent.empty:
        consistent = consistent.sort_values(
            ["combined_total_pnl", "minimum_regime_win_rate"], ascending=False
        ).reset_index(drop=True)

    return account_regime, eligible_rankings, consistent


def compute_daily_metrics(merged: pd.DataFrame) -> pd.DataFrame:
    """Create one row per day for the time-series analysis."""
    df = merged.dropna(subset=["date", "value"]).copy()
    daily = (
        df.groupby("date", as_index=False)
        .agg(
            sentiment_value=("value", "mean"),
            daily_pnl=("Closed PnL", "sum"),
            daily_average_pnl=("Closed PnL", "mean"),
            daily_win_rate=("is_win", "mean"),
            daily_trade_count=("Closed PnL", "size"),
            daily_size_usd=("Size USD", lambda s: s.abs().sum()),
            daily_average_size_usd=("Size USD", lambda s: s.abs().mean()),
            daily_fees=("Fee", "sum"),
        )
        .sort_values("date")
    )
    return daily


def correlation_analysis(
    merged: pd.DataFrame, daily: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute trade-level and daily-level Pearson correlations.

    Trade-level `is_win` is binary, so Pearson correlation is equivalent to a
    point-biserial correlation. Daily win-rate correlation is also reported to
    reduce the influence of days with many trades.
    """
    trade_cols = [
        "value",
        "Closed PnL",
        "net_pnl_after_fee",
        "Size USD",
        "is_win",
        "position_size_multiple",
        "Fee",
    ]
    trade_corr = merged[trade_cols].copy()
    trade_corr["Size USD"] = trade_corr["Size USD"].abs()
    trade_corr = trade_corr.corr(method="pearson", min_periods=3)

    daily_cols = [
        "sentiment_value",
        "daily_pnl",
        "daily_average_pnl",
        "daily_win_rate",
        "daily_trade_count",
        "daily_size_usd",
        "daily_average_size_usd",
        "daily_fees",
    ]
    daily_corr = daily[daily_cols].corr(method="pearson", min_periods=3)
    return trade_corr, daily_corr


# --- Statistical checks ------------------------------------------------------

def run_statistical_tests(merged: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Run:
    - Welch's t-test for Fear vs Greed PnL.
    - One-way ANOVA across all detailed sentiment classes.
    - Kruskal-Wallis as a non-parametric robustness check.
    - Pearson and Spearman correlations between sentiment value and key metrics.

    Statistical tests use all valid observations. Interpret p-values alongside
    effect sizes and highly skewed PnL distributions.
    """
    records: list[dict[str, Any]] = []
    details: dict[str, Any] = {}

    fear = merged.loc[merged["broad_regime"] == "Fear", "Closed PnL"].dropna()
    greed = merged.loc[merged["broad_regime"] == "Greed", "Closed PnL"].dropna()

    if len(fear) >= 2 and len(greed) >= 2:
        t_stat, t_p = stats.ttest_ind(fear, greed, equal_var=False, nan_policy="omit")
        pooled_sd = math.sqrt((fear.var(ddof=1) + greed.var(ddof=1)) / 2)
        cohen_d = safe_divide(fear.mean() - greed.mean(), pooled_sd)
        records.append(
            {
                "test": "Welch t-test: Fear vs Greed Closed PnL",
                "statistic": t_stat,
                "p_value": t_p,
                "effect_size": cohen_d,
                "effect_size_name": "Cohen's d (Fear - Greed)",
                "n": len(fear) + len(greed),
            }
        )
        details["fear_vs_greed"] = {
            "fear_n": int(len(fear)),
            "greed_n": int(len(greed)),
            "fear_mean": float(fear.mean()),
            "greed_mean": float(greed.mean()),
            "t_statistic": float(t_stat),
            "p_value": float(t_p),
            "cohen_d": float(cohen_d) if pd.notna(cohen_d) else np.nan,
        }

    pnl_groups = [
        group["Closed PnL"].dropna().values
        for _, group in merged.dropna(subset=["classification"]).groupby(
            "classification", observed=True
        )
        if group["Closed PnL"].notna().sum() >= 2
    ]
    if len(pnl_groups) >= 2:
        anova_stat, anova_p = stats.f_oneway(*pnl_groups)
        all_values = np.concatenate(pnl_groups)
        grand_mean = np.mean(all_values)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in pnl_groups)
        ss_total = np.sum((all_values - grand_mean) ** 2)
        eta_squared = safe_divide(ss_between, ss_total)
        records.append(
            {
                "test": "One-way ANOVA: Closed PnL across sentiment classes",
                "statistic": anova_stat,
                "p_value": anova_p,
                "effect_size": eta_squared,
                "effect_size_name": "Eta squared",
                "n": len(all_values),
            }
        )

        kw_stat, kw_p = stats.kruskal(*pnl_groups)
        records.append(
            {
                "test": "Kruskal-Wallis: Closed PnL across sentiment classes",
                "statistic": kw_stat,
                "p_value": kw_p,
                "effect_size": np.nan,
                "effect_size_name": "Not reported",
                "n": len(all_values),
            }
        )
        details["anova"] = {
            "statistic": float(anova_stat),
            "p_value": float(anova_p),
            "eta_squared": float(eta_squared) if pd.notna(eta_squared) else np.nan,
        }
        details["kruskal"] = {
            "statistic": float(kw_stat),
            "p_value": float(kw_p),
        }

    # Size is treated as absolute notional, and win is a 0/1 variable.
    correlation_pairs = {
        "Closed PnL": merged[["value", "Closed PnL"]].dropna(),
        "Absolute Size USD": merged[["value", "Size USD"]].dropna().assign(
            **{"Size USD": lambda x: x["Size USD"].abs()}
        ),
        "Win indicator": merged[["value", "is_win"]].dropna(),
        "Position-size multiple": merged[["value", "position_size_multiple"]].dropna(),
    }
    for metric_name, pair_df in correlation_pairs.items():
        target_col = pair_df.columns[1]
        if len(pair_df) >= 3 and pair_df["value"].nunique() > 1 and pair_df[target_col].nunique() > 1:
            pearson_r, pearson_p = stats.pearsonr(pair_df["value"], pair_df[target_col])
            spearman_r, spearman_p = stats.spearmanr(pair_df["value"], pair_df[target_col])
            records.extend(
                [
                    {
                        "test": f"Pearson correlation: sentiment value vs {metric_name}",
                        "statistic": pearson_r,
                        "p_value": pearson_p,
                        "effect_size": pearson_r,
                        "effect_size_name": "Pearson r",
                        "n": len(pair_df),
                    },
                    {
                        "test": f"Spearman correlation: sentiment value vs {metric_name}",
                        "statistic": spearman_r,
                        "p_value": spearman_p,
                        "effect_size": spearman_r,
                        "effect_size_name": "Spearman rho",
                        "n": len(pair_df),
                    },
                ]
            )
            details[f"corr_{metric_name}"] = {
                "pearson_r": float(pearson_r),
                "pearson_p": float(pearson_p),
                "spearman_r": float(spearman_r),
                "spearman_p": float(spearman_p),
                "n": int(len(pair_df)),
            }

    tests = pd.DataFrame(records)
    if not tests.empty:
        tests["significant_at_0.05"] = tests["p_value"] < ALPHA
    return tests, details


# --- Charts ------------------------------------------------------------------

def configure_plotting() -> None:
    """Use the same styling across all charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.figsize": FIGSIZE,
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "legend.frameon": True,
        }
    )


def plot_average_pnl(sentiment_perf: pd.DataFrame) -> None:
    """Plot average closed PnL by sentiment."""
    data = sentiment_perf.dropna(subset=["average_pnl"]).copy()
    plt.figure(figsize=FIGSIZE)
    ax = sns.barplot(data=data, x="classification", y="average_pnl", errorbar=None, color="steelblue")
    ax.axhline(0, linewidth=1, color="black")
    ax.set_title("Average Closed PnL by Bitcoin Market Sentiment")
    ax.set_xlabel("Sentiment classification")
    ax.set_ylabel("Average Closed PnL")
    ax.tick_params(axis="x", rotation=20)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9)
    save_current_figure("01_average_pnl_by_sentiment.png")


def plot_win_rate(sentiment_perf: pd.DataFrame) -> None:
    """Plot win rate by sentiment."""
    data = sentiment_perf.dropna(subset=["win_rate"]).copy()
    plt.figure(figsize=FIGSIZE)
    ax = sns.barplot(data=data, x="classification", y="win_rate", errorbar=None, color="steelblue")
    ax.set_title("Trade Win Rate by Bitcoin Market Sentiment")
    ax.set_xlabel("Sentiment classification")
    ax.set_ylabel("Win rate")
    ax.set_ylim(0, min(1.0, max(0.1, data["win_rate"].max() * 1.18)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.tick_params(axis="x", rotation=20)
    for container in ax.containers:
        labels = [f"{bar.get_height():.1%}" for bar in container]
        ax.bar_label(container, labels=labels, padding=3, fontsize=9)
    save_current_figure("02_win_rate_by_sentiment.png")


def plot_pnl_distribution(merged: pd.DataFrame) -> None:
    """Show the shape and spread of PnL in each sentiment class."""
    data = merged.dropna(subset=["classification", "Closed PnL"]).copy()
    if data.empty:
        return
    lower = data["Closed PnL"].quantile(PNL_PLOT_LOWER_QUANTILE)
    upper = data["Closed PnL"].quantile(PNL_PLOT_UPPER_QUANTILE)
    plot_data = data[data["Closed PnL"].between(lower, upper)].copy()

    plt.figure(figsize=(12, 7))
    ax = sns.violinplot(
        data=plot_data,
        x="classification",
        y="Closed PnL",
        inner=None,
        cut=0,
        density_norm="width",
    )
    sns.boxplot(
        data=plot_data,
        x="classification",
        y="Closed PnL",
        width=0.22,
        showfliers=False,
        boxprops={"facecolor": "white", "zorder": 3},
        ax=ax,
    )
    ax.axhline(0, linewidth=1, color="black")
    ax.set_title(
        "Closed PnL Distribution by Sentiment\n"
        f"Display clipped to {PNL_PLOT_LOWER_QUANTILE:.0%}–"
        f"{PNL_PLOT_UPPER_QUANTILE:.0%} quantiles; calculations use all data"
    )
    ax.set_xlabel("Sentiment classification")
    ax.set_ylabel("Closed PnL")
    ax.tick_params(axis="x", rotation=20)
    save_current_figure("03_pnl_distribution_by_sentiment.png")


def plot_daily_pnl_vs_sentiment(daily: pd.DataFrame) -> None:
    """Plot daily PnL and the Fear & Greed score on the same timeline."""
    if daily.empty:
        return
    fig, ax1 = plt.subplots(figsize=(14, 7))
    ax2 = ax1.twinx()

    line1 = ax1.plot(daily["date"], daily["daily_pnl"], label="Daily Closed PnL")
    line2 = ax2.plot(
        daily["date"],
        daily["sentiment_value"],
        linestyle="--",
        label="Fear & Greed value",
    )
    ax1.axhline(0, linewidth=1, color="black")
    ax1.set_title("Daily Trader PnL vs. Bitcoin Fear & Greed Value")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Daily total Closed PnL")
    ax2.set_ylabel("Fear & Greed value (0–100)")
    ax2.set_ylim(0, 100)

    lines = line1 + line2
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper left")
    fig.autofmt_xdate()
    save_current_figure("04_daily_pnl_vs_fear_greed.png")


def plot_correlation_heatmap(trade_corr: pd.DataFrame) -> None:
    """Plot the trade-level correlation matrix."""
    if trade_corr.empty:
        return
    labels = {
        "value": "Sentiment value",
        "Closed PnL": "Closed PnL",
        "net_pnl_after_fee": "Net PnL after fee",
        "Size USD": "Absolute size USD",
        "is_win": "Win indicator",
        "position_size_multiple": "Position-size multiple",
        "Fee": "Fee",
    }
    data = trade_corr.rename(index=labels, columns=labels)
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(
        data,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
    )
    ax.set_title("Trade-Level Correlation Matrix")
    save_current_figure("05_correlation_heatmap.png")


def plot_trade_volume_and_size(sentiment_perf: pd.DataFrame) -> None:
    """Plot trade count and average trade size by sentiment."""
    data = sentiment_perf.copy()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.barplot(data=data, x="classification", y="trades", errorbar=None, ax=axes[0], color="steelblue")
    axes[0].set_title("Trade Count by Sentiment")
    axes[0].set_xlabel("Sentiment classification")
    axes[0].set_ylabel("Number of trades")
    axes[0].tick_params(axis="x", rotation=25)

    sns.barplot(
        data=data,
        x="classification",
        y="average_size_usd",
        errorbar=None,
        ax=axes[1],
        color="steelblue",
    )
    axes[1].set_title("Average Absolute Trade Size by Sentiment")
    axes[1].set_xlabel("Sentiment classification")
    axes[1].set_ylabel("Average |Size USD|")
    axes[1].tick_params(axis="x", rotation=25)

    save_current_figure("06_trade_volume_and_size_by_sentiment.png")


def plot_side_behavior(side_perf: pd.DataFrame) -> None:
    """Compare BUY and SELL performance in Fear, Neutral, and Greed."""
    if side_perf.empty:
        return
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=side_perf,
        x="broad_regime",
        y="average_pnl",
        hue="Side",
        errorbar=None,
        order=[x for x in ["Fear", "Neutral", "Greed"] if x in side_perf["broad_regime"].unique()],
    )
    ax.axhline(0, linewidth=1, color="black")
    ax.set_title("Average Closed PnL: BUY vs. SELL by Broad Sentiment Regime")
    ax.set_xlabel("Broad sentiment regime")
    ax.set_ylabel("Average Closed PnL")
    save_current_figure("07_buy_sell_pnl_by_regime.png")


# --- Build the written findings from the results ----------------------------

def build_findings(
    overall: dict[str, Any],
    sentiment_perf: pd.DataFrame,
    side_perf: pd.DataFrame,
    consistent: pd.DataFrame,
    daily_corr: pd.DataFrame,
    test_details: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Turn the result tables into a short, data-backed summary."""
    findings: list[str] = []
    recommendations: list[str] = []

    valid_perf = sentiment_perf.dropna(subset=["average_pnl"])
    if not valid_perf.empty:
        best = valid_perf.loc[valid_perf["average_pnl"].idxmax()]
        worst = valid_perf.loc[valid_perf["average_pnl"].idxmin()]
        findings.append(
            f"**PnL varies across sentiment classes:** {best['classification']} had "
            f"the highest average trade PnL ({fmt_number(best['average_pnl'])}), while "
            f"{worst['classification']} had the lowest ({fmt_number(worst['average_pnl'])})."
        )
        recommendations.append(
            f"Use sentiment-specific risk limits: consider allowing more risk only in "
            f"{best['classification']} after validating the effect out of sample, and "
            f"tighten sizing or entry criteria in {worst['classification']}."
        )

    valid_win = sentiment_perf.dropna(subset=["win_rate"])
    if not valid_win.empty:
        best_win = valid_win.loc[valid_win["win_rate"].idxmax()]
        worst_win = valid_win.loc[valid_win["win_rate"].idxmin()]
        findings.append(
            f"**Hit rate changes with sentiment:** win rate ranged from "
            f"{fmt_pct(worst_win['win_rate'])} in {worst_win['classification']} to "
            f"{fmt_pct(best_win['win_rate'])} in {best_win['classification']}."
        )
        recommendations.append(
            "Calibrate entry thresholds by regime rather than using one universal signal; "
            "require stronger confirmation where historical win rate is lower."
        )

    fg = test_details.get("fear_vs_greed")
    if fg:
        mean_diff = fg["fear_mean"] - fg["greed_mean"]
        winner = "Fear" if mean_diff > 0 else "Greed"
        findings.append(
            f"**Fear vs. Greed:** average PnL was {fmt_number(fg['fear_mean'])} in Fear "
            f"and {fmt_number(fg['greed_mean'])} in Greed. The difference favored "
            f"{winner} by {fmt_number(abs(mean_diff))} per trade and was "
            f"{significance_text(fg['p_value'])} (Welch p={fg['p_value']:.4g}, "
            f"Cohen's d={fmt_number(fg['cohen_d'])})."
        )
        if fg["p_value"] < ALPHA:
            recommendations.append(
                f"Treat the {winner} regime as a potentially meaningful strategy feature, "
                "but confirm stability with rolling or walk-forward validation before deployment."
            )
        else:
            recommendations.append(
                "Do not trade on the Fear-vs-Greed mean difference alone; the sample does not "
                "provide strong statistical evidence at the 5% level."
            )

    # Daily correlations are more interpretable for daily sentiment than repeating
    # the same daily score for every trade.
    if "sentiment_value" in daily_corr.index:
        for col, label in [
            ("daily_pnl", "daily total PnL"),
            ("daily_win_rate", "daily win rate"),
            ("daily_average_size_usd", "average daily trade size"),
        ]:
            if col in daily_corr.columns and pd.notna(daily_corr.loc["sentiment_value", col]):
                r = daily_corr.loc["sentiment_value", col]
                findings.append(
                    f"**Continuous sentiment relationship:** Fear & Greed value had a "
                    f"daily Pearson correlation of {r:.3f} with {label}; this is "
                    f"{'positive' if r > 0 else 'negative'} and "
                    f"{'weak' if abs(r) < 0.3 else 'moderate' if abs(r) < 0.6 else 'strong'} "
                    "in magnitude."
                )
                break

    if not side_perf.empty and side_perf["average_pnl"].notna().any():
        best_side = side_perf.loc[side_perf["average_pnl"].idxmax()]
        worst_side = side_perf.loc[side_perf["average_pnl"].idxmin()]
        findings.append(
            f"**Direction matters by regime:** the strongest observed combination was "
            f"{best_side['Side']} during {best_side['broad_regime']} "
            f"(average PnL {fmt_number(best_side['average_pnl'])}, win rate "
            f"{fmt_pct(best_side['win_rate'])}); the weakest was {worst_side['Side']} "
            f"during {worst_side['broad_regime']} (average PnL "
            f"{fmt_number(worst_side['average_pnl'])})."
        )
        recommendations.append(
            f"Evaluate a regime-direction filter that prioritizes {best_side['Side']} setups "
            f"in {best_side['broad_regime']} and reduces exposure to "
            f"{worst_side['Side']} setups in {worst_side['broad_regime']}."
        )

    leverage_rows = sentiment_perf.dropna(subset=["average_position_size_multiple"])
    if not leverage_rows.empty:
        highest = leverage_rows.loc[
            leverage_rows["average_position_size_multiple"].idxmax()
        ]
        findings.append(
            f"**Position-size proxy:** {highest['classification']} showed the highest mean "
            f"notional-to-start-position multiple ({fmt_number(highest['average_position_size_multiple'])}). "
            "This is a sizing proxy, not true leverage, because account equity/margin is unavailable."
        )
        recommendations.append(
            "Add account equity, margin used, and liquidation-distance fields to calculate true "
            "leverage and test whether excessive leverage drives regime-specific drawdowns."
        )

    findings.append(
        f"**Trader heterogeneity is material:** the dataset contains "
        f"{overall['unique_accounts']:,} accounts and {overall['unique_coins']:,} coins; "
        f"{len(consistent):,} accounts met the strict consistency rule of adequate activity "
        "and positive total PnL in both Fear and Greed."
    )
    recommendations.append(
        "Use account-level fixed effects or hierarchical models so aggregate results are not "
        "dominated by a few high-volume traders. Consider mirroring only traders whose edge "
        "persists across regimes and after fees."
    )

    # Keep the report focused at 5–8 findings.
    return findings[:8], recommendations[:7]


def write_markdown_summary(
    overall: dict[str, Any],
    findings: list[str],
    recommendations: list[str],
    tests: pd.DataFrame,
    consistent: pd.DataFrame,
) -> None:
    """Write the final findings and recommendations to markdown."""
    date_min = overall.get("date_min") or "N/A"
    date_max = overall.get("date_max") or "N/A"
    if date_min != "N/A":
        date_min = pd.Timestamp(date_min).strftime("%Y-%m-%d %H:%M")
    if date_max != "N/A":
        date_max = pd.Timestamp(date_max).strftime("%Y-%m-%d %H:%M")

    lines = [
        "# Trader Performance vs. Bitcoin Market Sentiment",
        "",
        "## Executive summary",
        "",
        f"The analysis covers **{overall['total_trades']:,} trades**, "
        f"**{overall['unique_accounts']:,} accounts**, and **{overall['unique_coins']:,} coins** "
        f"from **{date_min}** through **{date_max}**. "
        f"Total Closed PnL was **{fmt_number(overall['total_closed_pnl'])}**, average Closed PnL "
        f"was **{fmt_number(overall['average_closed_pnl'])}** per trade, and the overall win "
        f"rate was **{fmt_pct(overall['overall_win_rate'])}**. Sentiment was matched to "
        f"**{overall['matched_sentiment_trades']:,}** trades.",
        "",
        "## Key findings",
        "",
    ]
    lines.extend(f"{i}. {finding}" for i, finding in enumerate(findings, start=1))

    lines.extend(["", "## Actionable recommendations", ""])
    lines.extend(f"{i}. {rec}" for i, rec in enumerate(recommendations, start=1))

    lines.extend(
        [
            "",
            "## Statistical interpretation",
            "",
            "The analysis reports Welch's t-test for broad Fear versus Greed, one-way ANOVA "
            "across detailed sentiment classes, a non-parametric Kruskal-Wallis robustness "
            "check, and Pearson/Spearman correlations. A p-value below 0.05 is treated as "
            "statistically significant, but economic magnitude, distribution skew, repeated "
            "trades from the same accounts, and multiple testing must also be considered.",
            "",
        ]
    )
    if not tests.empty:
        compact_tests = tests[["test", "statistic", "p_value", "effect_size", "n"]].copy()
        lines.append(compact_tests.to_markdown(index=False, floatfmt=".4g"))
    else:
        lines.append("Insufficient valid observations were available for statistical testing.")

    lines.extend(
        [
            "",
            "## Consistently profitable traders",
            "",
            f"A trader qualifies only if they have at least {MIN_TRADES_FOR_CONSISTENCY} trades "
            "in both broad Fear and Greed regimes and positive total PnL in each. This rule "
            "reduces rankings driven by very small samples.",
            "",
        ]
    )
    if not consistent.empty:
        display_cols = [
            "Account",
            "fear_trades",
            "greed_trades",
            "fear_total_pnl",
            "greed_total_pnl",
            "combined_total_pnl",
            "fear_win_rate",
            "greed_win_rate",
        ]
        lines.append(consistent[display_cols].head(10).to_markdown(index=False, floatfmt=".3f"))
    else:
        lines.append("No account met the strict consistency rule in the available data.")

    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- The Fear & Greed score is daily, while trades are intraday; every trade on a "
            "given date receives the same sentiment value.",
            "- Closed PnL may be recorded only on closing or reducing transactions, so treating "
            "every row as an independent realized trade can overstate the effective sample size.",
            "- Trades from the same account are not independent. A panel model or clustered "
            "standard errors would be more rigorous than simple row-level tests.",
            "- True leverage cannot be calculated from the supplied schema because account "
            "equity and margin used are absent. The reported position-size multiple is only a proxy.",
            "- Results are observational and do not establish that sentiment causes performance.",
            "- Multiple comparisons, coin mix, market volatility, and trader selection may "
            "confound the observed relationships.",
            "",
            "## Recommended next steps",
            "",
            "1. Add BTC returns, realized volatility, funding rates, open interest, account "
            "equity, and true leverage/margin data.",
            "2. Reconstruct complete positions or round trips so entry and exit behavior is "
            "measured consistently.",
            "3. Use account- and coin-level fixed effects, clustered standard errors, and "
            "walk-forward validation.",
            "4. Test non-linear sentiment effects, lags, interactions with BUY/SELL direction, "
            "and regime transitions rather than only same-day levels.",
            "5. Validate any strategy rule on a holdout period including fees, slippage, and "
            "capacity constraints.",
        ]
    )

    path = OUTPUT_DIR / "analysis_summary.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    logging.info("Saved markdown summary: %s", path)


# --- Run everything ----------------------------------------------------------

def main() -> None:
    """Run the analysis from raw CSVs through to saved outputs."""
    configure_logging()
    ensure_directories()
    validate_input_files()
    configure_plotting()

    logging.info("Loading source CSV files...")
    sentiment_raw, trades_raw = load_data()

    # Requirement: print shape, dtypes, head, and null summary for each raw dataset.
    print_dataset_audit(sentiment_raw, "Fear & Greed")
    print_dataset_audit(trades_raw, "Historical trades")

    logging.info("Cleaning sentiment data...")
    sentiment = prepare_sentiment_data(sentiment_raw)
    logging.info("Cleaning historical trade data...")
    trades = prepare_trade_data(trades_raw)
    logging.info("Merging datasets by date...")
    merged = merge_datasets(trades, sentiment)

    # Save cleaned data for traceability and reuse.
    save_table(sentiment, "cleaned_sentiment.csv")
    save_table(trades, "cleaned_trades.csv")
    save_table(merged, "merged_trades_with_sentiment.csv")

    logging.info("Computing descriptive and core performance analyses...")
    overall = compute_overall_stats(merged)
    sentiment_perf = sentiment_performance_table(merged)
    side_perf = side_regime_table(merged)
    account_regime, account_rankings, consistent = account_regime_analysis(merged)
    daily = compute_daily_metrics(merged)
    trade_corr, daily_corr = correlation_analysis(merged, daily)
    tests, test_details = run_statistical_tests(merged)

    # Print overall stats requested by the assignment.
    print("\n" + "=" * 88)
    print("OVERALL ANALYSIS STATISTICS")
    print("=" * 88)
    for key, value in overall.items():
        print(f"{key}: {value}")

    print("\nPerformance by sentiment:")
    print(sentiment_perf.to_string(index=False))
    print("\nBUY/SELL behavior by broad regime:")
    print(side_perf.to_string(index=False))
    print("\nStatistical tests:")
    print(tests.to_string(index=False) if not tests.empty else "No tests available.")

    # Save all analytical tables.
    save_table(pd.DataFrame([overall]), "overall_statistics.csv")
    save_table(sentiment_perf, "performance_by_sentiment.csv")
    save_table(side_perf, "buy_sell_by_regime.csv")
    save_table(account_regime, "account_performance_by_regime.csv")
    save_table(account_rankings, "eligible_account_rankings.csv")
    save_table(consistent, "consistently_profitable_accounts.csv")
    save_table(daily, "daily_metrics.csv")
    save_table(trade_corr.reset_index().rename(columns={"index": "metric"}), "trade_correlations.csv")
    save_table(daily_corr.reset_index().rename(columns={"index": "metric"}), "daily_correlations.csv")
    save_table(tests, "statistical_tests.csv")

    # Preserve machine-readable test details and configuration.
    metadata = {
        "configuration": {
            "min_trades_per_account_regime": MIN_TRADES_PER_ACCOUNT_REGIME,
            "min_trades_for_consistency": MIN_TRADES_FOR_CONSISTENCY,
            "alpha": ALPHA,
            "pnl_plot_quantiles": [PNL_PLOT_LOWER_QUANTILE, PNL_PLOT_UPPER_QUANTILE],
            "random_seed": RANDOM_SEED,
        },
        "statistical_test_details": test_details,
    }
    (OUTPUT_DIR / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )

    logging.info("Creating figures...")
    plot_average_pnl(sentiment_perf)
    plot_win_rate(sentiment_perf)
    plot_pnl_distribution(merged)
    plot_daily_pnl_vs_sentiment(daily)
    plot_correlation_heatmap(trade_corr)
    plot_trade_volume_and_size(sentiment_perf)
    plot_side_behavior(side_perf)

    findings, recommendations = build_findings(
        overall=overall,
        sentiment_perf=sentiment_perf,
        side_perf=side_perf,
        consistent=consistent,
        daily_corr=daily_corr,
        test_details=test_details,
    )
    write_markdown_summary(
        overall=overall,
        findings=findings,
        recommendations=recommendations,
        tests=tests,
        consistent=consistent,
    )

    print("\n" + "=" * 88)
    print("KEY FINDINGS")
    print("=" * 88)
    for i, finding in enumerate(findings, start=1):
        print(f"{i}. {finding.replace('**', '')}")

    print("\n" + "=" * 88)
    print("ACTIONABLE RECOMMENDATIONS")
    print("=" * 88)
    for i, recommendation in enumerate(recommendations, start=1):
        print(f"{i}. {recommendation}")

    logging.info("Analysis complete. Outputs are available in: %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
