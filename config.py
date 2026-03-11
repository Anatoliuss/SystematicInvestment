import os
from typing import Tuple
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = str(Path(__file__).resolve().parent)
ENV_PATH = Path(BASE_DIR) / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DATA_DIR = os.path.join(BASE_DIR, "data_wrds")
os.makedirs(DATA_DIR, exist_ok=True)

BENCHMARK = "QQQ"
PRIMARY_CONFIG = {
    "AAPL": {
        "AVGO": "sympathetic", 
        "QCOM": "sympathetic",
        "SWKS": "sympathetic", 
        "MU": "sympathetic", 
        "TSM": "sympathetic",
    },
    "NVDA": {
        "TSM": "sympathetic",   # TSMC — sole foundry for NVDA chips
        "MU": "sympathetic",    # Micron — GDDR memory on every GPU
        "AVGO": "sympathetic",  # Broadcom — data center networking peer
        "QCOM": "sympathetic",  # Qualcomm — semiconductor peer
    },
    "XOM": {
        "SLB": "sympathetic",   # Schlumberger — oilfield services supplier
        "DAL": "competitive",   # Delta Air Lines — fuel costs inverse
        "UAL": "competitive",   # United Airlines — fuel costs inverse
    },
    "NKE": {
        "FL": "sympathetic",    # Foot Locker — ~70% athletic footwear from Nike
        "UA": "competitive",    # Under Armour — direct athletic competitor
        "LULU": "competitive",  # Lululemon — athletic apparel competitor
    },
    "GS": {
        "MS": "sympathetic",    # Morgan Stanley — closest IB peer
        "JPM": "sympathetic",   # JPMorgan — banking peer
    },
    "V": {
        "MA": "sympathetic",    # Mastercard — payment duopoly peer, V leads
    },
    "DOW": {
        "XOM": "competitive",   # ExxonMobil — oil/gas feedstock cost (oil up = DOW margins down)
        "GM": "sympathetic",    # GM — automotive plastics customer
        "F": "sympathetic",     # Ford — automotive plastics customer
    },
}

# -----------------------------
# Params now interpreted as HOURLY bars
# -----------------------------
class Params:
    impulse_bars: int = 1

    # Floor thresholds (used as minimums when vol-adaptive is active)
    min_abs_impulse_abret: float = 0.002
    underreact_max: float = 0.005  # relaxed from 0.001 to let more trades through

    # Volatility multipliers (used for adaptive thresholds)
    vol_window: int = 40   # Rolling hours for historical volatility
    impulse_vol_mult: float = 0.5  # Need 0.5x hourly volatility to trigger
    underreact_vol_mult: float = 1.5  # Allowed drift relative to hourly volatility

    early_window_bars: int = 2

    # Hold period candidates (hourly bars) — kept short to capture
    # the immediate lag-lead effect before it dissipates
    hold_candidates: list = [4, 6]

    # Dynamic Hold times / TP / SL
    max_hold_bars: int = 20
    tp_vol_mult: float = 3.0   # Take profit at 3.0x hourly volatility
    sl_vol_mult: float = 1.0   # Stop loss at 1.0x hourly volatility

    roundtrip_cost_bps: float = 10.0


P = Params()

# Train/Test requested:
# Train: 2016-2017 (i.e., 2016-2018 boundary)
# Test : 2018-2020
TARGET_START = "2016-01-01"
TARGET_END = "2020-12-31"

TRAIN_END_EXCLUSIVE = "2018-01-01"  # train: dates < this
TEST_START_INCLUSIVE = "2018-01-01"  # test: dates >= this
