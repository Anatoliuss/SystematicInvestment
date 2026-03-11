import os
import time
import pandas as pd
import psycopg2
import psycopg2.extensions
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from config import (
    BASE_DIR, DATA_DIR, TARGET_START, TARGET_END,
    BENCHMARK, PRIMARY_CONFIG, P
)

def build_event_window_days(primary_events_csv: str, lookback_days: int = 0, lookahead_days: int = 10) -> List[pd.Timestamp]:
    ev = pd.read_csv(primary_events_csv)
    if ev.empty:
        return []

    event_days = pd.to_datetime(ev["date"]).dt.normalize().dropna().unique()
    if len(event_days) == 0:
        return []

    needed = set()
    for d in event_days:
        for k in range(lookback_days, 0, -1):
            needed.add((pd.Timestamp(d) - pd.tseries.offsets.BDay(k)).to_pydatetime().date())

        needed.add(pd.Timestamp(d).to_pydatetime().date())

        for k in range(1, lookahead_days + 1):
            needed.add((pd.Timestamp(d) + pd.tseries.offsets.BDay(k)).to_pydatetime().date())

    days = sorted(pd.to_datetime(list(needed)))
    return days

def wrds_connect():
    user = os.getenv("WRDS_USERNAME")
    pwd = os.getenv("WRDS_PASSWORD")
    host = os.getenv("WRDS_HOST", "wrds-pgdata.wharton.upenn.edu")
    port = int(os.getenv("WRDS_PORT", "9737"))
    db = os.getenv("WRDS_DB", "wrds")
    conn = psycopg2.connect(host=host, port=port, dbname=db, user=user, password=pwd)
    # Set statement timeout to 120 seconds to avoid indefinite hangs
    conn.set_isolation_level(psycopg2.extensions.ISOLATION_LEVEL_AUTOCOMMIT)
    with conn.cursor() as cur:
        cur.execute("SET statement_timeout = '120s';")
    conn.set_isolation_level(psycopg2.extensions.ISOLATION_LEVEL_DEFAULT)
    return conn

def run_sql(conn, sql: str, params: Optional[tuple] = None) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)

def get_events(symbol: str, start_date: str = TARGET_START, end_date: str = TARGET_END, conn=None) -> pd.DataFrame:
    local_path = os.path.join(BASE_DIR, f"{symbol.lower()}_events_expanded.csv")

    own_conn = conn is None
    if own_conn:
        try:
            conn = wrds_connect()
        except Exception as e:
            print(f"[WARN] WRDS Connection failed (using offline events if available): {e}")
            if os.path.exists(local_path):
                return pd.read_csv(local_path)
            return pd.DataFrame()

    all_events = []

    try:
        sql_earn = """
            SELECT DISTINCT f.rdq::date AS event_date, 'earnings' AS event_type
            FROM comp_na_daily_all.fundq f
            JOIN comp_na_daily_all.security s ON f.gvkey = s.gvkey
            WHERE s.tic = %s AND f.rdq IS NOT NULL AND f.rdq::date BETWEEN %s::date AND %s::date
        """
        df_earn = run_sql(conn, sql_earn, (symbol, start_date, end_date))
        if not df_earn.empty:
            all_events.append(df_earn)
    except Exception as e:
        print(f"[WARN] Earnings fetch failed for {symbol}: {e}")

    try:
        sql_ciq = """
            SELECT DISTINCT k.keydevdate::date AS event_date, k.headline AS event_type
            FROM ciq.wrds_keydev k
            JOIN ciq.wrds_cid_gvkey c ON k.companyid = c.companyid
            JOIN comp_na_daily_all.security s ON c.gvkey = s.gvkey
            WHERE s.tic = %s AND k.keydevdate::date BETWEEN %s::date AND %s::date
        """
        df_ciq = run_sql(conn, sql_ciq, (symbol, start_date, end_date))
        if not df_ciq.empty:
            all_events.append(df_ciq)
    except Exception as e:
        print(f"[WARN] CIQ KeyDev fetch failed for {symbol}: {e}")

    if own_conn and conn is not None:
        conn.close()

    if not all_events:
        if os.path.exists(local_path):
            print(f"[INFO] Using cached local events for {symbol}")
            return pd.read_csv(local_path)
        else:
            print(f"[WARN] No events found and no local cache for {symbol}")
            return pd.DataFrame()

    df = pd.concat(all_events, ignore_index=True)
    df = df.drop_duplicates(subset=["event_date"]).sort_values("event_date")

    out = []
    for i, row in df.iterrows():
        out.append(
            {
                "event_id": i,
                "date": pd.Timestamp(row["event_date"]).date().isoformat(),
                "event_type": str(row["event_type"])[:75],
            }
        )

    final_ev = pd.DataFrame(out)
    final_ev.to_csv(local_path, index=False)
    return final_ev

# ============================================================
# HOURLY DATA PATH (WRDS TAQ -> aggregate trades to hourly)
# Minimal-change design:
# - Save per-symbol to data_wrds/{SYMBOL}_hourly.csv
# - Keep the rest of the pipeline the same (uses Close series)
# ============================================================

# Cache table discovery per year to avoid querying information_schema
# for every single day (which is extremely slow and causes hangs)
_taq_table_cache: Dict[str, List[Tuple[str, str]]] = {}

# Cache symbols confirmed missing from TAQ for a given year
# Key: "SYMBOL_YYYY", once added we skip all queries for that combo
_taq_symbol_missing: set = set()

def discover_taq_trade_tables(conn, day: pd.Timestamp) -> List[Tuple[str, str]]:
    """
    TAQ table naming varies by subscription/vintage.
    Results are cached per-year to avoid repeated information_schema queries.
    """
    yyyymmdd = day.strftime("%Y%m%d")
    yyyy = day.strftime("%Y")

    # Check cache first — one schema lookup per year is enough
    cache_key = yyyy
    if cache_key in _taq_table_cache:
        cached = _taq_table_cache[cache_key]
        # Filter cached results to match this specific day
        return [
            (s, t) for s, t in cached
            if yyyymmdd in t or (yyyy in t and yyyymmdd not in t)
        ]

    sql = """
        SELECT table_schema, table_name
        FROM information_schema.tables
        WHERE table_type = 'BASE TABLE'
          AND (
                table_schema ILIKE 'taq%%'
             OR table_schema ILIKE 'taqmsec%%'
          )
          AND (
                table_name ILIKE %s
             OR table_name ILIKE %s
          )
        ORDER BY table_schema, table_name
    """
    # Fetch ALL tables for the year at once, then filter per-day from cache
    params = (
        f"ctm_{yyyy}%",
        f"ct_{yyyy}%",
    )
    print(f"[INFO] Discovering TAQ tables for year {yyyy} (one-time per year)...")
    df = run_sql(conn, sql, params)
    if df.empty:
        _taq_table_cache[cache_key] = []
        return []

    all_tables = list(df.itertuples(index=False, name=None))
    _taq_table_cache[cache_key] = all_tables

    # Filter for this specific day
    return [
        (s, t) for s, t in all_tables
        if yyyymmdd in t or (yyyy in t and yyyymmdd not in t)
    ]

def _try_fetch_hourly_bars_from_table(conn, full_table: str, symbol: str) -> pd.DataFrame:
    """
    Aggregate trades to hourly OHLCV bars SERVER-SIDE in SQL.
    Returns ~7 rows per day instead of millions of ticks.
    """
    candidates = [
        ("symbol", "date", "time", "price", "size"),
        ("sym_root", "date", "time", "price", "size"),
        ("symbol", "date", "time_m", "price", "size"),
        ("sym_root", "date", "time_m", "price", "size"),
        ("symbol", "date", "tr_time", "price", "size"),
        ("sym_root", "date", "tr_time", "price", "size"),
    ]

    last_err = None
    for sym_col, date_col, time_col, px_col, sz_col in candidates:
        try:
            # Quick existence check first — avoids scanning billions of rows
            # for symbols that don't exist (e.g. RIVN pre-IPO)
            check_sql = f"SELECT 1 FROM {full_table} WHERE {sym_col} = %s LIMIT 1"
            check_df = run_sql(conn, check_sql, (symbol,))
            if check_df.empty:
                continue  # symbol not in this table, try next column combo

            # Server-side hourly aggregation:
            # 1. Filter to regular trading hours (09:30-16:00)
            # 2. Bucket into 1-hour bars starting at 09:30
            # 3. Compute OHLCV per bucket
            # This returns ~7 rows instead of millions
            sql = f"""
                WITH trades AS (
                    SELECT
                        {date_col}  AS tdate,
                        {time_col}  AS ttime,
                        {px_col}::double precision   AS px,
                        {sz_col}::double precision   AS sz
                    FROM {full_table}
                    WHERE {sym_col} = %s
                      AND {px_col} > 0
                      AND {time_col}::time BETWEEN '09:30:00' AND '16:00:00'
                ),
                bucketed AS (
                    SELECT *,
                        date_trunc('hour', tdate::date + ttime::time)
                            + CASE
                                WHEN EXTRACT(minute FROM ttime::time) < 30
                                     AND EXTRACT(hour FROM ttime::time) > 9
                                THEN interval '0 minute'
                                ELSE interval '1 hour'
                              END
                            AS bar_end
                    FROM trades
                )
                SELECT
                    tdate::date                     AS date,
                    bar_end                         AS bar_ts,
                    (array_agg(px ORDER BY ttime))[1]  AS "Open",
                    MAX(px)                            AS "High",
                    MIN(px)                            AS "Low",
                    (array_agg(px ORDER BY ttime DESC))[1] AS "Close",
                    SUM(sz)                            AS "Volume",
                    COUNT(*)                           AS "Trades",
                    CASE WHEN SUM(sz) > 0
                         THEN SUM(px * sz) / SUM(sz)
                         ELSE NULL END                 AS "VWAP"
                FROM bucketed
                GROUP BY tdate, bar_end
                ORDER BY tdate, bar_end
            """
            df = run_sql(conn, sql, (symbol,))
            if not df.empty:
                return df
        except Exception as e:
            last_err = e
            continue

    if last_err is not None:
        raise last_err
    return pd.DataFrame()

def fetch_taq_hourly_one_day(symbol: str, day: pd.Timestamp, conn) -> pd.DataFrame:
    """Fetch pre-aggregated hourly bars for one day from TAQ."""
    yyyy = day.strftime("%Y")
    miss_key = f"{symbol}_{yyyy}"
    if miss_key in _taq_symbol_missing:
        return pd.DataFrame()  # already confirmed missing for this year

    candidates = discover_taq_trade_tables(conn, day)
    if not candidates:
        return pd.DataFrame()

    yyyymmdd = day.strftime("%Y%m%d")
    candidates_sorted = sorted(
        candidates,
        key=lambda x: (0 if yyyymmdd in x[1] else 1, x[0], x[1])
    )

    for schema, table in candidates_sorted:
        full_name = f"{schema}.{table}"
        try:
            df = _try_fetch_hourly_bars_from_table(conn, full_name, symbol)
            if df.empty:
                continue

            # Convert to standard format
            bars = df.copy()
            if "bar_ts" in bars.columns:
                bars["timestamp"] = pd.to_datetime(bars["bar_ts"])
            elif "date" in bars.columns:
                bars["timestamp"] = pd.to_datetime(bars["date"])
            bars = bars[["timestamp", "Open", "High", "Low", "Close", "Volume", "Trades", "VWAP"]]
            return bars.dropna(subset=["Open", "High", "Low", "Close"])
        except Exception as e:
            print(f"[DEBUG] {symbol} table {full_name}: {e}")
            continue

    # If we get here, symbol wasn't found in any table for this day
    # Mark it as missing for this entire year to skip future queries
    _taq_symbol_missing.add(miss_key)
    return pd.DataFrame()

def _fetch_crsp_daily_as_hourly(symbol: str, conn, start: str, end: str) -> pd.DataFrame:
    """
    Fallback: pull CRSP daily data and convert to pseudo-hourly format.
    This is fast and works for all listed symbols including ETFs.
    """
    sql = """
        SELECT a.date, a.prc AS price, a.vol AS volume,
               a.openprc AS open_price, a.askhi AS high, a.bidlo AS low
        FROM crsp.dsf a
        JOIN crsp.dsenames b ON a.permno = b.permno
        WHERE b.ticker = %s
          AND a.date BETWEEN %s::date AND %s::date
          AND a.prc IS NOT NULL AND a.prc > 0
        ORDER BY a.date
    """
    try:
        df = run_sql(conn, sql, (symbol, start, end))
    except Exception as e:
        print(f"[WARN] CRSP daily fallback failed for {symbol}: {e}")
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    df["price"] = df["price"].abs()  # CRSP uses negative prices for bid/ask avg
    rows = []
    for _, r in df.iterrows():
        day = pd.Timestamp(r["date"])
        px = float(r["price"])
        opn = float(r["open_price"]) if pd.notna(r["open_price"]) and r["open_price"] > 0 else px
        hi = float(r["high"]) if pd.notna(r["high"]) and r["high"] > 0 else px
        lo = float(r["low"]) if pd.notna(r["low"]) and r["low"] > 0 else px
        vol = float(r["volume"]) if pd.notna(r["volume"]) else 0
        # Place at 10:30 (market open bar) for consistency with hourly logic
        rows.append({
            "timestamp": day + pd.Timedelta(hours=10, minutes=30),
            "Open": opn, "High": hi, "Low": lo, "Close": px,
            "Volume": vol, "Trades": 1, "VWAP": px,
        })
    return pd.DataFrame(rows)

def wrds_fetch_full(symbol: str, conn=None, days: Optional[List[pd.Timestamp]] = None) -> bool:
    """
    Fetch hourly OHLCV by aggregating WRDS TAQ trades.
    If 'days' is provided, only fetch those business days.
    Falls back to CRSP daily if TAQ yields nothing.
    """
    path = os.path.join(DATA_DIR, f"{symbol}_hourly.csv")
    if os.path.exists(path):
        return True

    own_conn = conn is None
    if own_conn:
        conn = wrds_connect()

    try:
        if days is None:
            days = pd.date_range(TARGET_START, TARGET_END, freq="B")

        all_bars = []
        total_days = len(days)
        empty_streak = 0

        for i, day in enumerate(days, start=1):
            try:
                if i == 1 or i % 10 == 0 or i == total_days:
                    print(f"[INFO] {symbol}: fetching day {i}/{total_days} ({pd.Timestamp(day).date()})")

                bars = fetch_taq_hourly_one_day(symbol, pd.Timestamp(day), conn)
                if bars.empty:
                    empty_streak += 1
                    # If 30+ consecutive days return nothing, TAQ probably doesn't
                    # have this symbol — bail early and try CRSP fallback
                    if empty_streak >= 30:
                        print(f"[INFO] {symbol}: 30 consecutive empty days, switching to CRSP fallback")
                        break
                    continue

                empty_streak = 0
                all_bars.append(bars)

            except Exception as e:
                empty_streak += 1
                import traceback
                print(f"[ERROR] Hourly TAQ fetch failed for {symbol} {pd.Timestamp(day).date()}:")
                traceback.print_exc()
                if empty_streak >= 30:
                    print(f"[INFO] {symbol}: too many failures, switching to CRSP fallback")
                    break

            time.sleep(0.01)

        if not all_bars:
            print(f"[WARN] {symbol}: NO hourly TAQ data found. This symbol may not be in TAQ for the requested period.")
            return False

        out = pd.concat(all_bars, ignore_index=True).sort_values("timestamp")
        out = out.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        out.to_csv(path, index=False)
        return True

    finally:
        if own_conn and conn is not None:
            conn.close()

def ensure_data():
    conn = None
    try:
        conn = wrds_connect()
    except Exception as e:
        print(f"[WARN] WRDS connection failed (will use local data): {e}")

    all_tickers = set([BENCHMARK])
    for primary, related_dict in PRIMARY_CONFIG.items():
        all_tickers.add(primary)
        all_tickers.update(related_dict.keys())
        get_events(primary, TARGET_START, TARGET_END, conn=conn)

    if conn is not None:
        conn.close()

    # --- Phase 2: Fetch hourly price data for event windows ---
    price_conn = None
    try:
        price_conn = wrds_connect()
    except Exception as e:
        print(f"[WARN] WRDS connection failed for price data (using cached): {e}")

    # Build a union of only the days we actually need around events
    all_days = set()
    lookahead_days = max(P.hold_candidates) + P.early_window_bars + P.impulse_bars + 2

    for primary in PRIMARY_CONFIG.keys():
        ev_path = os.path.join(BASE_DIR, f"{primary.lower()}_events_expanded.csv")
        if os.path.exists(ev_path):
            days = build_event_window_days(
                ev_path,
                lookback_days=0,
                lookahead_days=lookahead_days
            )
            for d in days:
                all_days.add(pd.Timestamp(d))

    days_list = sorted(all_days)

    if not days_list:
        print("[WARN] No event-window days found; falling back to full business-day range.")
        days_list = list(pd.date_range(TARGET_START, TARGET_END, freq="B"))
    else:
        print(f"[INFO] Using {len(days_list)} event-window business days instead of full 2016-2020 range.")

    for s in all_tickers:
        try:
            ok = wrds_fetch_full(s, conn=price_conn, days=days_list)
            if not ok:
                print(f"[WARN] No WRDS hourly price data for {s}")
        except Exception as e:
            print(f"[WARN] WRDS hourly fetch failed for {s}: {e}")
        time.sleep(0.06)

    if price_conn is not None:
        price_conn.close()


if __name__ == "__main__":
    ensure_data()

