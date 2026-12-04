Python 3.13.14 (tags/v3.13.14:fd17997, Jun 10 2026, 13:03:48) [MSC v.1944 64 bit (AMD64)] on win32
Enter "help" below or click "Help" above for more information.
!pip install -q yfinance pandas numpy requests matplotlib

import datetime as dt
import io
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import requests
import yfinance as yf

cur_yr = dt.date.today().year
initial_capital = float(input("Enter STARTING amount (e.g., 1000) [default 1000]: ") or 1000.0)
start_year = int(input(f"Enter START year (1997-{cur_yr}) [default 1997]: ") or 1997)
end_year = int(input(f"Enter END year ({start_year}-{cur_yr}) [default {cur_yr}]: ") or cur_yr)
tax_choice = input("Apply 28% capital gains tax on realized sales? (y/n) [default y]: ").strip().lower()
tax_rate = 0.0 if tax_choice == "n" else 0.28


def get_sp500_history():
    url = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df["date"] = pd.to_datetime(dt.date.today().strftime("%Y-%m-%d"))
        return df
    except Exception:
        wiki = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        html = requests.get(wiki, headers={"User-Agent": "Mozilla/5.0"}, timeout=15).text
        df = pd.read_html(io.StringIO(html))[0]
        return [x.replace(".", "-") for x in df["Symbol"].tolist()]


def get_constituents(hist, date_str):
    if isinstance(hist, list):
        return hist
    if "Symbol" in hist.columns:
        return sorted([x.strip().replace(".", "-") for x in hist["Symbol"].tolist() if isinstance(x, str) and x.strip()])
    if "tickers" not in hist.columns:
        return []
    sub = hist[hist["date"] <= pd.to_datetime(date_str)]
    row = hist.iloc[0] if sub.empty else sub.iloc[-1]
    return sorted([x.strip().replace(".", "-") for x in str(row["tickers"]).split(",") if x.strip()])


def get_tiered_weights(top_tickers):
    """
    Assigns 4.0% each to ranks #1-#10 (40% total)
    and 1.5% each to ranks #11-#50 (60% total), normalized to 100%.
    """
    raw_weights = {}
    for rank, ticker in enumerate(top_tickers):
        raw_weights[ticker] = 0.04 if rank < 10 else 0.015
    total_w = sum(raw_weights.values())
    return {t: w / total_w for t, w in raw_weights.items()}


hist = get_sp500_history()
tickers = {"SPY"}
for yr in range(start_year - 1, end_year + 1):
    tickers.update(get_constituents(hist, f"{yr}-01-01"))
    tickers.update(get_constituents(hist, f"{yr}-12-31"))

print(f"\nDownloading data for {len(tickers)} tickers...")
raw = yf.download(
    sorted(list(tickers)),
    start=f"{start_year - 1}-01-01",
    end=dt.date.today().strftime("%Y-%m-%d"),
    auto_adjust=True,
    progress=False,
    threads=True,
)
prices = raw["Close"].ffill()

# Track live positions: {ticker: {"value": float, "basis": float}}
holdings = {}
cash = initial_capital
loss_carryforward = 0.0
last_reb = None
curves, logs = [], []

for yr in range(start_year, end_year + 1):
    active = [c for c in get_constituents(hist, f"{yr-1}-12-31") if c in prices.columns and c != "SPY"]
    prior = prices.loc[f"{yr-1}-01-01":f"{yr-1}-12-31", active].dropna(axis=1, how="any")
    if prior.empty:
        continue

    rets = (prior.iloc[-1] / prior.iloc[0]) - 1.0
    top50 = rets.sort_values(ascending=False).head(50).index.tolist()
    target_weights = get_tiered_weights(top50)

    days = prices.loc[f"{yr}-01-01":f"{yr}-12-31"].index
    if len(days) == 0:
        continue

    entry = days[0]
    if last_reb is not None:
        elig = days[days >= last_reb + pd.Timedelta(days=366)]
        if len(elig) > 0:
            entry = elig[0]

    if yr < end_year:
        ndays = prices.loc[f"{yr+1}-01-01":f"{yr+1}-12-31"].index
        nelig = ndays[ndays >= entry + pd.Timedelta(days=366)]
        exit_dt = nelig[0] if len(nelig) > 0 else prices.index[-1]
    else:
        exit_dt = prices.index[-1]

    period = prices.loc[entry:exit_dt]
    if len(period) < 2:
        continue

    # REBALANCE AT `entry` DATE
    realized_net = 0.0
    kept_tickers = [t for t in holdings if t in top50]

    for t in list(holdings.keys()):
        if t not in top50:
            pos = holdings.pop(t)
            realized_net += pos["value"] - pos["basis"]
            cash += pos["value"]

    
    pre_rebalance_equity = cash + sum(pos["value" ] for pos in holdings.values())

    for t in kept_tickers:
        pos = holdings[t]
        target_pre_val = pre_rebalance_equity * target_weights[t]
        if pos["value"] > target_pre_val:
            sell_amt = pos["value"] - target_pre_val
            sell_frac = sell_amt / pos["value"]
            basis_sold = pos["basis"] * sell_frac
            realized_net += sell_amt - basis_sold
            pos["value"] -= sell_amt
            pos["basis"] -= basis_sold
            cash += sell_amt

    #Deduct 28% capital gains tax on net realized gains (applying prior loss carryforwards)
    if realized_net < 0:
        loss_carryforward += abs(realized_net)
        tax_paid = 0.0
    else:
        taxable_gain = max(0.0, realized_net - loss_carryforward)
        loss_carryforward = max(0.0, loss_carryforward - realized_net)
        tax_paid = taxable_gain * tax_rate

    cash -= tax_paid

    # Invest remaining cash into new & under-target stocks according to tiered weights (4% / 1.5%)
    post_tax_equity = cash + sum(pos["value"] for pos in holdings.values())
    buy_needs = {}
    for t in top50:
        target_val = post_tax_equity * target_weights[t]
        cur_val = holdings[t]["value"] if t in holdings else 0.0
        buy_needs[t] = max(0.0, target_val - cur_val)

    total_needed = sum(buy_needs.values())
    scale = (cash / total_needed) if total_needed > 0 else 0.0

    for t in top50:
        add_amt = buy_needs[t] * scale
        if t in holdings:
            holdings[t]["value"] += add_amt
            holdings[t]["basis"] += add_amt
        else:
            holdings[t] = {"value": add_amt, "basis": add_amt}
        cash -= add_amt

    cash = max(0.0, cash)

    
    slice_df = period[top50].ffill()
    norm_growth = slice_df.div(slice_df.iloc[0]).fillna(1.0)
    init_vals = pd.Series({t: holdings[t]["value"] for t in top50})
    daily_stock_vals = norm_growth.mul(init_vals, axis=1)
    series = daily_stock_vals.sum(axis=1) + cash

    if curves:
        series = series.iloc[1:]
    curves.append(series)

    end_vals = daily_stock_vals.iloc[-1]
    for t in top50:
        holdings[t]["value"] = float(end_vals[t])
... 
...     spy_start_price = prices["SPY"].loc[curves[0].index[0]]
...     spy_end_val = (period["SPY"].iloc[-1] / spy_start_price) * initial_capital
...     spy_yr_ret = ((period["SPY"].iloc[-1] / period["SPY"].iloc[0]) - 1.0) * 100
...     top50_yr_ret = ((series.iloc[-1] / post_tax_equity) - 1.0) * 100
... 
...     logs.append({
...         "Year": yr,
...         "Entry": entry.strftime("%Y-%m-%d"),
...         "Exit": exit_dt.strftime("%Y-%m-%d"),
...         "Kept": len(kept_tickers),
...         "Tax_Paid_$": round(tax_paid, 2),
...         "Tiered50_Yr_%": round(top50_yr_ret, 2),
...         "SPY_Yr_%": round(spy_yr_ret, 2),
...         "Tiered50_Cap_$": round(series.iloc[-1], 2),
...         "SPY_Cap_$": round(spy_end_val, 2),
...     })
...     last_reb = exit_dt
... 
... full_curve = pd.concat(curves)
... logs_df = pd.DataFrame(logs)
... spy_sub = prices["SPY"].loc[full_curve.index[0]:full_curve.index[-1]]
... spy_curve = (spy_sub / spy_sub.iloc[0]) * initial_capital
... 
... print(f"\n=== TIERED TOP 50 (4% Top 10 / 1.5% Next 40) VS. S&P 500 (${initial_capital:,.0f} Start | {start_year}–{end_year}) ===")
... print(logs_df.to_string(index=False))
... 
... fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), gridspec_kw={"height_ratios": [2, 1]})
... ax1.plot(full_curve.index, full_curve.values, label=f"Tiered Top 50 (${full_curve.iloc[-1]:,.0f})", color="#2563eb", lw=2.2)
... ax1.plot(spy_curve.index, spy_curve.values, label=f"S&P 500 Buy & Hold (${spy_curve.iloc[-1]:,.0f})", color="#16a34a", ls="--", lw=2)
... ax1.set_title(f"Tiered Top 50 (4% / 1.5%) vs. S&P 500 (${initial_capital:,.0f} Start | {start_year}–{end_year})", fontsize=13, fontweight="bold")
... ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
... ax1.legend(loc="upper left")
... ax1.grid(True, alpha=0.3)
... 
... x = np.arange(len(logs_df))
... ax2.bar(x - 0.18, logs_df["Tiered50_Yr_%"], 0.36, label="Tiered Top 50 Annual %", color="#2563eb")
... ax2.bar(x + 0.18, logs_df["SPY_Yr_%"], 0.36, label="S&P 500 Annual %", color="#16a34a")
... ax2.axhline(0, color="black", lw=0.8)
... ax2.set_xticks(x)
... ax2.set_xticklabels(logs_df["Year"].astype(str))
... ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
... ax2.legend(loc="upper left")
... ax2.grid(True, alpha=0.3)
... 
... plt.tight_layout()
