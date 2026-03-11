import os
import math
import json
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List

from config import (
    BASE_DIR, DATA_DIR, TARGET_START, TARGET_END,
    TRAIN_END_EXCLUSIVE, TEST_START_INCLUSIVE,
    BENCHMARK, PRIMARY_CONFIG, P
)

def load_local_prices() -> pd.DataFrame:
    all_tickers = set([BENCHMARK])
    for p, r in PRIMARY_CONFIG.items():
        all_tickers.add(p)
        all_tickers.update(r.keys())

    dfs = {}
    for sym in all_tickers:
        path = os.path.join(DATA_DIR, f"{sym}_hourly.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, parse_dates=["timestamp"])
        df = df.drop_duplicates(subset=["timestamp"]).set_index("timestamp").sort_index()
        dfs[sym] = df["Close"].astype(float)

    if not dfs:
        raise FileNotFoundError("No hourly CSVs found in data_wrds/ (expected *_hourly.csv)")

    return pd.DataFrame(dfs).sort_index().ffill()

def max_drawdown(ret_series: pd.Series) -> float:
    if len(ret_series) == 0:
        return 0.0
    curve = (1 + ret_series.fillna(0)).cumprod()
    peak = curve.cummax()
    dd = (curve / peak) - 1
    return float(dd.min())

def perf_metrics(df: pd.DataFrame, n_opportunities: int) -> Dict:
    if df.empty:
        return {"n_opportunities": n_opportunities, "n_trades": 0, "signal_rate": 0.0}
    net = df["net_ret"]
    raw = df["trade_ret"]
    ab = df["trade_abret"]
    gp = float(net[net > 0].sum())
    gl = float(-net[net < 0].sum())
    pf = gp / gl if gl > 0 else float("inf")
    std = float(net.std(ddof=1)) if len(net) > 1 else 0.0
    sharpe = float((net.mean() / std) * math.sqrt(len(net))) if std > 0 else 0.0
    return {
        "n_opportunities": n_opportunities,
        "n_trades": int(len(df)),
        "signal_rate": float(len(df) / n_opportunities) if n_opportunities else 0.0,
        "win_rate_net": float((net > 0).mean()),
        "win_rate_raw": float((raw > 0).mean()),
        "avg_net_ret": float(net.mean()),
        "median_net_ret": float(net.median()),
        "std_net_ret": std,
        "avg_raw_ret": float(raw.mean()),
        "avg_abret": float(ab.mean()),
        "total_net_ret": float(net.sum()),
        "profit_factor": float(pf) if pf != float("inf") else "Infinity",
        "expectancy_net": float(net.mean()),
        "sharpe_like": sharpe,
        "max_drawdown": max_drawdown(net),
    }

def _event_to_bar_index(closes_index: pd.DatetimeIndex, event_date_str: str) -> int:
    event_day = pd.Timestamp(event_date_str).normalize()
    target_ts = event_day + pd.Timedelta(hours=10, minutes=30)

    loc = closes_index.get_indexer([target_ts], method="bfill")[0]
    if loc == -1 or loc >= len(closes_index):
        return -1

    if closes_index[loc].normalize() != event_day:
        return -1

    return int(loc)

def simulate_events(primary: str, related_dict: Dict[str, str], closes: pd.DataFrame, ev_dates: List[str]):
    """
    related_dict: {ticker: relationship} where relationship is 'sympathetic' or 'competitive'.
    Sympathetic stocks are expected to co-move with the primary.
    Competitive stocks are expected to move opposite to the primary.
    """
    rets = closes.pct_change().fillna(0)
    abrets = rets.subtract(rets[BENCHMARK], axis=0)

    trades = []

    for d in ev_dates:
        idx = _event_to_bar_index(closes.index, d)
        if idx == -1:
            continue

        imp_start = idx
        imp_end = min(idx + P.impulse_bars, len(closes))
        if imp_start >= imp_end:
            continue

        impulse = float(abrets[primary].iloc[imp_start:imp_end].sum())
        if abs(impulse) < P.min_abs_impulse_abret:
            continue

        base_direction = 1 if impulse > 0 else -1

        early_start = imp_end
        early_end = min(early_start + P.early_window_bars, len(closes))
        if early_start >= early_end:
            continue

        entry_idx = early_end

        for t, relationship in related_dict.items():
            # Flip direction for competitive stocks:
            # If TSLA is up, competitors should go DOWN, so we short them
            if relationship == "competitive":
                direction = -base_direction
            else:
                direction = base_direction

            early = float(direction * abrets[t].iloc[early_start:early_end].sum())
            if early > P.underreact_max:
                continue

            for h in P.hold_candidates:
                exit_idx = min(entry_idx + h, len(closes) - 1)
                if exit_idx <= entry_idx:
                    continue

                trade_abret = float(direction * abrets[t].iloc[entry_idx: exit_idx + 1].sum())

                rp_entry = float(closes[t].iloc[entry_idx])
                rp_exit = float(closes[t].iloc[exit_idx])
                if not np.isfinite(rp_entry) or not np.isfinite(rp_exit) or rp_entry <= 0:
                    continue

                trade_ret = float(direction * ((rp_exit / rp_entry) - 1.0))
                net = float(trade_ret - (P.roundtrip_cost_bps / 10000.0))

                trades.append(
                    {
                        "date": d,
                        "primary": primary,
                        "ticker": t,
                        "relationship": relationship,
                        "hold_bars": int(h),
                        "primary_impulse_abret": float(impulse),
                        "direction": direction,
                        "early_underreaction": float(early),
                        "trade_abret": float(trade_abret),
                        "trade_ret": float(trade_ret),
                        "net_ret": float(net),
                    }
                )

    return pd.DataFrame(trades)

def choose_hold(df: pd.DataFrame, ticker: str) -> int:
    tdf = df[df["ticker"] == ticker]
    if tdf.empty:
        return P.hold_candidates[0]

    score = tdf.groupby("hold_bars")["net_ret"].sum()
    if score.empty:
        return P.hold_candidates[0]

    return int(score.idxmax())

def run_for_primary(primary: str, related_dict: Dict[str, str], closes: pd.DataFrame):
    ev_path = os.path.join(BASE_DIR, f"{primary.lower()}_events_expanded.csv")
    if not os.path.exists(ev_path):
        ev_path = os.path.join(BASE_DIR, f"{primary.lower()}_earnings_events_expanded.csv")

    if not os.path.exists(ev_path):
        return pd.DataFrame(), {"error": f"No events found for {primary}"}

    ev = pd.read_csv(ev_path)
    dates = sorted(ev["date"].tolist())
    dates = [d for d in dates if (d >= TARGET_START and d <= TARGET_END)]

    if len(dates) < 3:
        return pd.DataFrame(), {"error": f"Not enough dates for {primary}", "dates": dates}

    train_dates = [d for d in dates if d < TRAIN_END_EXCLUSIVE]
    test_dates = [d for d in dates if d >= TEST_START_INCLUSIVE]

    if len(train_dates) < 2 or len(test_dates) < 1:
        return pd.DataFrame(), {
            "error": "Not enough events in train/test under the 2016-2018 / 2018-2020 split",
            "train_n": len(train_dates),
            "test_n": len(test_dates),
            "dates": dates
        }

    related = list(related_dict.keys())
    all_sims = simulate_events(primary, related_dict, closes, dates)

    if all_sims.empty:
        return pd.DataFrame(), {"error": "No valid trades generated for these events", "dates": dates}

    all_sims["set"] = all_sims["date"].apply(lambda x: "train" if x < TRAIN_END_EXCLUSIVE else "test")

    train_sims = all_sims[all_sims["set"] == "train"]
    best_hold = {t: choose_hold(train_sims, t) for t in related}

    final_trades = []
    for t in related:
        h = best_hold[t]
        final_trades.append(all_sims[(all_sims["ticker"] == t) & (all_sims["hold_bars"] == h)])

    if final_trades:
        trades = pd.concat(final_trades, ignore_index=True).sort_values("date")
    else:
        trades = pd.DataFrame()

    n_opp_train = len(train_dates) * len(related)
    n_opp_test = len(test_dates) * len(related)
    n_opp_all = len(dates) * len(related)

    train_df = trades[trades["set"] == "train"] if not trades.empty else pd.DataFrame()
    test_df = trades[trades["set"] == "test"] if not trades.empty else pd.DataFrame()

    summary = {
        "primary": primary,
        "dates": dates,
        "train_dates": train_dates,
        "test_dates": test_dates,
        "best_hold_by_ticker": best_hold,
        "train": perf_metrics(train_df, n_opp_train),
        "test": perf_metrics(test_df, n_opp_test),
        "all": perf_metrics(trades, n_opp_all),
    }
    return trades, summary


def main():
    try:
        closes = load_local_prices()
    except Exception as e:
        print(f"Error loading local prices: {e}")
        return

    all_summaries = {}
    all_trades = []

    for primary, related_dict in PRIMARY_CONFIG.items():
        print(f"Processing {primary}...")
        trades, summary = run_for_primary(primary, related_dict, closes)
        all_summaries[primary] = summary

        if not trades.empty:
            all_trades.append(trades)
            trades.to_csv(os.path.join(BASE_DIR, f"{primary.lower()}_lag_wrds_trades.csv"), index=False)

        with open(os.path.join(BASE_DIR, f"{primary.lower()}_lag_wrds_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

    if all_trades:
        pd.concat(all_trades, ignore_index=True).to_csv(
            os.path.join(BASE_DIR, "lag_wrds_trades_all.csv"), index=False
        )

    print("\n=== WRDS SUMMARY ===")
    for k, v in all_summaries.items():
        print(f"\n{k}")
        if "error" in v:
            print(v)
        else:
            print("train", v["train"])
            print("test ", v["test"])
            print("all  ", v["all"])
            print("best_hold", v["best_hold_by_ticker"])

if __name__ == "__main__":
    main()
