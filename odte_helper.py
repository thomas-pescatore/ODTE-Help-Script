#!/usr/bin/env python3
"""
ODTE Options Helper (Paper Trading / Scanner)
---------------------------------------------
- Screens same-day expiry (ODTE) options on popular symbols (SPY, QQQ, TSLA, etc.)
- Filters by max spend (e.g., $20 per trade), volume/OI, and delta range
- Provides bracket targets (take-profit / stop-loss) and simple paper-trade tracking
- Uses yfinance (free; data may be delayed). Designed for education/paper-trading only.

Usage examples:
  python odte_helper.py scan --symbols SPY QQQ --max-spend 20 --side calls --delta 0.15 0.35
  python odte_helper.py scan --symbols SPY --side puts --max-spend 20 --delta 0.05 0.15 --min-volume 2000
  python odte_helper.py paper --symbol SPY --side calls --max-spend 20 --delta 0.15 0.30 --take 50 --stop 35 --poll 30

Install deps:
  pip install yfinance pandas numpy tabulate pytz
"""

import argparse
import datetime as dt
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import time
import sys
import math

import pandas as pd
import numpy as np
from tabulate import tabulate
import yfinance as yf
import pytz


NY_TZ = pytz.timezone("America/New_York")


@dataclass
class ScanConfig:
    symbols: List[str]
    max_spend: float = 20.0      # dollars to spend per trade
    side: str = "calls"          # "calls" or "puts"
    delta_range: Tuple[float, float] = (0.15, 0.35)
    min_volume: int = 500
    min_oi: int = 200
    top_n: int = 8
    include_weeklies_only: bool = False


@dataclass
class TradePlan:
    symbol: str
    option_type: str  # "call" or "put"
    expiry: str
    strike: float
    last_price: float
    bid: float
    ask: float
    delta: float
    gamma: Optional[float]
    volume: int
    open_interest: int
    contracts: int
    entry: float
    stop: float
    target: float
    notional: float
    option_symbol: Optional[str] = None  # yfinance option symbol not always exposed
    underlying_price: Optional[float] = None


def is_market_open(now: Optional[dt.datetime] = None) -> bool:
    if now is None:
        now = dt.datetime.now(tz=NY_TZ)
    # Regular hours: 9:30–16:00 ET, weekdays
    if now.weekday() >= 5:
        return False
    open_time = now.replace(hour=9, minute=30, second=0, microsecond=0)
    close_time = now.replace(hour=16, minute=0, second=0, microsecond=0)
    return open_time <= now <= close_time


def nearest_expiry_today(ticker: yf.Ticker) -> Optional[str]:
    """Return the nearest expiration that is today (ODTE)."""
    try:
        exps = ticker.options
        if not exps:
            return None
        today = dt.datetime.now(tz=NY_TZ).date()
        for e in exps:
            try:
                d = dt.datetime.strptime(e, "%Y-%m-%d").date()
                if d == today:
                    return e
            except Exception:
                continue
        # If there isn't exactly-today expiry, take the nearest upcoming one (warn user)
        # ODTE flow is only same-day; return None to be strict:
        return None
    except Exception:
        return None


def fetch_chain(symbol: str, expiry: str, side: str) -> pd.DataFrame:
    t = yf.Ticker(symbol)
    if side == "calls":
        chain = t.option_chain(expiry).calls
        chain["type"] = "call"
    else:
        chain = t.option_chain(expiry).puts
        chain["type"] = "put"
    # yfinance sometimes lacks greeks intraday—gracefully handle
    for col in ["delta", "gamma"]:
        if col not in chain.columns:
            chain[col] = np.nan
    return chain


def screen_contracts(df: pd.DataFrame, cfg: ScanConfig, last_underlying: float) -> pd.DataFrame:
    # Price per contract is LastPrice * 100
    df = df.copy()
    df["premium"] = df["lastPrice"] * 100.0
    df["spend_ok"] = df["premium"] <= cfg.max_spend + 1e-9  # include equal
    lo, hi = cfg.delta_range
    # Some rows have NaN delta; we exclude them unless config range spans None
    df["delta_ok"] = df["delta"].between(lo, hi, inclusive="both")
    df["liq_ok"] = (df["volume"] >= cfg.min_volume) & (df["openInterest"] >= cfg.min_oi)
    df["spread"] = (df["ask"] - df["bid"]).replace([np.inf, -np.inf], np.nan)
    df["spread_pct"] = np.where(df["ask"] > 0, (df["ask"] - df["bid"]) / df["ask"], np.nan)
    df["spread_ok"] = df["spread_pct"] <= 0.35  # cap slippage
    df["moneyness"] = np.where(df["type"] == "call",
                               (last_underlying - df["strike"]) / last_underlying,
                               (df["strike"] - last_underlying) / last_underlying)
    # Score: prioritize tighter spreads, higher volume, delta mid-range, near-ATM-ish
    # Normalize columns safely
    vol_norm = (df["volume"] - df["volume"].min()) / (df["volume"].max() - df["volume"].min() + 1e-9)
    spread_norm = 1.0 - np.clip(df["spread_pct"].fillna(1.0), 0, 1.0)
    delta_mid = (cfg.delta_range[0] + cfg.delta_range[1]) / 2.0
    delta_dev = 1.0 - (df["delta"].fillna(delta_mid) - delta_mid).abs() / (cfg.delta_range[1] - cfg.delta_range[0] + 1e-9)
    atm_pref = 1.0 - df["moneyness"].abs()
    df["score"] = (0.45 * spread_norm) + (0.35 * vol_norm) + (0.15 * delta_dev) + (0.05 * atm_pref)
    # Keep candidates
    filt = df["spend_ok"] & df["delta_ok"] & df["liq_ok"] & df["spread_ok"]
    return df.loc[filt].sort_values("score", ascending=False)


def make_trade_plans(symbol: str, side: str, expiry: str, cfg: ScanConfig) -> Tuple[pd.DataFrame, List[TradePlan]]:
    t = yf.Ticker(symbol)
    hist = t.history(period="1d", interval="1m")
    last_underlying = float(hist["Close"].iloc[-1]) if len(hist) else float(t.fast_info.get("last_price", np.nan))
    chain = fetch_chain(symbol, expiry, side)
    screened = screen_contracts(chain, cfg, last_underlying).head(cfg.top_n)

    plans: List[TradePlan] = []
    for _, row in screened.iterrows():
        # How many contracts can we buy with max_spend? Use ask for conservative sizing
        ask = float(row["ask"])
        if ask <= 0 or np.isnan(ask):
            continue
        max_contracts = int(cfg.max_spend // (ask * 100))
        if max_contracts < 1:
            continue

        entry = ask  # assume buy at ask
        take = entry * (1 + default_take_pct())
        stop = entry * (1 - default_stop_pct())
        notional = entry * 100 * max_contracts

        plans.append(TradePlan(
            symbol=symbol,
            option_type=row["type"],
            expiry=expiry,
            strike=float(row["strike"]),
            last_price=float(row["lastPrice"]),
            bid=float(row["bid"]),
            ask=ask,
            delta=float(row["delta"]) if not np.isnan(row["delta"]) else float("nan"),
            gamma=float(row["gamma"]) if not np.isnan(row["gamma"]) else None,
            volume=int(row["volume"]),
            open_interest=int(row["openInterest"]),
            contracts=max_contracts,
            entry=entry,
            stop=stop,
            target=take,
            notional=notional,
            option_symbol=None,
            underlying_price=last_underlying
        ))
    return screened, plans


def default_take_pct():
    # ODTE lotto targets often 30-100% — start with 50% take-profit
    return 0.50


def default_stop_pct():
    # Tight stops to avoid decay bleed; default 35%
    return 0.35


def pretty_print_plans(plans: List[TradePlan]):
    if not plans:
        print("No qualifying contracts found under your constraints.")
        return
    headers = ["Symbol", "Type", "Expiry", "Strike", "Bid", "Ask", "Δ", "Vol", "OI",
               "Contracts", "Entry", "Target(+%)", "Stop(-%)", "Spend"]
    rows = []
    for p in plans:
        rows.append([
            p.symbol,
            p.option_type,
            p.expiry,
            f"{p.strike:.2f}",
            f"{p.bid:.2f}",
            f"{p.ask:.2f}",
            f"{p.delta:.2f}" if not math.isnan(p.delta) else "na",
            p.volume,
            p.open_interest,
            p.contracts,
            f"{p.entry:.2f}",
            f"{p.target:.2f} ({int(default_take_pct()*100)}%)",
            f"{p.stop:.2f} ({int(default_stop_pct()*100)}%)",
            f"${p.notional:,.2f}"
        ])
    print(tabulate(rows, headers=headers, tablefmt="github"))


def cmd_scan(cfg: ScanConfig):
    rows: List[Dict] = []
    for sym in cfg.symbols:
        t = yf.Ticker(sym)
        expiry = nearest_expiry_today(t)
        if not expiry:
            print(f"[{sym}] No ODTE expiration found for today.")
            continue
        screened, plans = make_trade_plans(sym, cfg.side, expiry, cfg)
        pretty_print_plans(plans)
        if len(plans):
            for p in plans:
                rows.append({
                    "symbol": p.symbol,
                    "type": p.option_type,
                    "expiry": p.expiry,
                    "strike": p.strike,
                    "bid": p.bid,
                    "ask": p.ask,
                    "delta": p.delta,
                    "volume": p.volume,
                    "open_interest": p.open_interest,
                    "contracts": p.contracts,
                    "entry": p.entry,
                    "stop": p.stop,
                    "target": p.target,
                    "spend": p.notional
                })
    if rows:
        df = pd.DataFrame(rows)
        out = f"odte_scan_{dt.datetime.now(NY_TZ).strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(out, index=False)
        print(f"\nSaved scan to {out}")


def poll_option_price(symbol: str, expiry: str, strike: float, option_type: str) -> Optional[Tuple[float, float, float]]:
    """
    Re-fetch option chain row to approximate current bid/ask/last.
    Returns (bid, ask, last) or None on failure.
    """
    try:
        side = "calls" if option_type == "call" else "puts"
        chain = fetch_chain(symbol, expiry, side)
        row = chain.loc[chain["strike"] == strike]
        if len(row) == 0:
            return None
        r = row.iloc[0]
        bid, ask, lastp = float(r["bid"]), float(r["ask"]), float(r["lastPrice"])
        return bid, ask, lastp
    except Exception:
        return None


def paper_session(symbol: str, side: str, max_spend: float, delta_lo: float, delta_hi: float,
                  take_pct: float, stop_pct: float, poll: int):
    t = yf.Ticker(symbol)
    expiry = nearest_expiry_today(t)
    if not expiry:
        print(f"[{symbol}] No ODTE expiration today. Exiting.")
        return

    cfg = ScanConfig(symbols=[symbol], max_spend=max_spend, side=side, delta_range=(delta_lo, delta_hi))
    _, plans = make_trade_plans(symbol, side, expiry, cfg)
    if not plans:
        print("Nothing matched your filters to start a paper trade.")
        return

    plan = plans[0]
    print("\nSelected contract:")
    pretty_print_plans([plan])

    # Override default brackets if user supplied
    entry = plan.ask
    tp = entry * (1 + take_pct / 100.0)
    sl = entry * (1 - stop_pct / 100.0)
    qty = plan.contracts

    print(f"\nEntering PAPER position: {qty}x {symbol} {expiry} {plan.strike} {plan.option_type.upper()} @ {entry:.2f}")
    print(f"TP: {tp:.2f} (+{take_pct}%), SL: {sl:.2f} (-{stop_pct}%)")
    print("Polling... Press Ctrl+C to stop.\n")

    log = []
    try:
        while True:
            if not is_market_open():
                print("Market appears closed or outside regular hours. Stopping.")
                break
            quote = poll_option_price(symbol, expiry, plan.strike, plan.option_type)
            if quote is None:
                print("Failed to refresh quote; retrying...")
                time.sleep(poll)
                continue
            bid, ask, lastp = quote
            mid = (bid + ask) / 2.0 if bid and ask else lastp
            now = dt.datetime.now(NY_TZ).strftime("%Y-%m-%d %H:%M:%S")
            pnl_per_contract = (mid - entry) * 100.0
            pnl_pct = ((mid / entry) - 1.0) * 100.0 if entry > 0 else float("nan")
            status = "OPEN"
            if mid >= tp:
                status = "TP HIT"
            elif mid <= sl:
                status = "SL HIT"

            line = {
                "time": now,
                "bid": bid,
                "ask": ask,
                "last": lastp,
                "mid": mid,
                "pnl_per_contract_$": pnl_per_contract,
                "pnl_pct": pnl_pct,
                "status": status
            }
            log.append(line)

            # Print a compact line
            print(f"[{now}] mid={mid:.2f}  PnL/ct=${pnl_per_contract:+.2f} ({pnl_pct:+.1f}%)  {status}")
            if status != "OPEN":
                break
            time.sleep(poll)
    except KeyboardInterrupt:
        print("\nStopped by user.")

    # Save log
    df = pd.DataFrame(log)
    out = f"odte_paper_{symbol}_{dt.datetime.now(NY_TZ).strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved paper trade log to {out}")


def parse_args():
    p = argparse.ArgumentParser(description="ODTE Options Helper (scanner + paper trading)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Scan
    s = sub.add_parser("scan", help="Screen ODTE contracts")
    s.add_argument("--symbols", nargs="+", default=["SPY", "QQQ", "TSLA"], help="Symbols to scan")
    s.add_argument("--max-spend", type=float, default=20.0, help="Max dollars per trade (total spend)")
    s.add_argument("--side", choices=["calls", "puts"], default="calls", help="Call or put side to scan")
    s.add_argument("--delta", nargs=2, type=float, default=[0.15, 0.35], metavar=("LO", "HI"),
                   help="Delta range filter (e.g., 0.15 0.35)")
    s.add_argument("--min-volume", type=int, default=500, help="Minimum option volume")
    s.add_argument("--min-oi", type=int, default=200, help="Minimum open interest")
    s.add_argument("--top-n", type=int, default=8, help="Show top N candidates")
    s.add_argument("--weeklies-only", action="store_true", help="(Hint flag) Prefer weekly expiries only")

    # Paper
    ppr = sub.add_parser("paper", help="Start a simple paper-trading session for one symbol")
    ppr.add_argument("--symbol", required=True, help="Underlying symbol, e.g., SPY")
    ppr.add_argument("--side", choices=["calls", "puts"], default="calls")
    ppr.add_argument("--max-spend", type=float, default=20.0)
    ppr.add_argument("--delta", nargs=2, type=float, default=[0.15, 0.30], metavar=("LO", "HI"))
    ppr.add_argument("--take", type=float, default=50.0, help="Take-profit percent (default 50%)")
    ppr.add_argument("--stop", type=float, default=35.0, help="Stop-loss percent (default 35%)")
    ppr.add_argument("--poll", type=int, default=30, help="Seconds between quote refreshes")

    return p.parse_args()


def main():
    args = parse_args()
    if args.cmd == "scan":
        cfg = ScanConfig(
            symbols=[s.upper() for s in args.symbols],
            max_spend=args.max_spend,
            side=args.side,
            delta_range=(args.delta[0], args.delta[1]),
            min_volume=args.min_volume,
            min_oi=args.min_oi,
            top_n=args.top_n,
            include_weeklies_only=args.weeklies_only
        )
        cmd_scan(cfg)
    elif args.cmd == "paper":
        delta_lo, delta_hi = args.delta
        side = "calls" if args.side == "calls" else "puts"
        paper_session(args.symbol.upper(), side, args.max_spend, delta_lo, delta_hi, args.take, args.stop, args.poll)
    else:
        print("Unknown command.")


if __name__ == "__main__":
    # Basic risk disclaimer for command-line runs
    print("** EDUCATIONAL USE ONLY **  Options are risky and can result in total loss. This tool is for paper trading.")
    main()
