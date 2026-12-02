import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup

try:
    from curl_cffi import requests as cffi_requests
    HAS_CFFI = True
except ImportError:
    HAS_CFFI = False

CSV_FILE = "daily_patterns.csv"
FINVIZ_URL = "https://finviz.com/screener.ashx?v=111&f=cap_microunder,sh_curvol_o500,sh_price_u20,ta_change_u20&o=-change"
YAHOO_SCREENER_IDS = ["small_cap_gainers", "most_actives", "day_gainers"]


def fetch_url(url, timeout=15):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://finviz.com/",
    }
    if HAS_CFFI:
        return cffi_requests.get(url, headers=headers, impersonate="chrome", timeout=timeout)
    return requests.get(url, headers=headers, timeout=timeout)


def get_target_tickers(limit=30):
    tickers = []
    try:
        res = fetch_url(FINVIZ_URL)
        if res.status_code == 200:
            soup = BeautifulSoup(res.text, "html.parser")
            for a in soup.find_all("a", href=True):
                if "quote.ashx?t=" in a["href"]:
                    t = a.text.strip()
                    if t.isalpha() and t.isupper() and 1 <= len(t) <= 5 and t not in tickers:
                        tickers.append(t)
    except Exception as e:
        print(f"[알림] Finviz 연결 예외 ({e}) -> 야후 백업 병행")

    if len(tickers) < 10:
        for scr_id in YAHOO_SCREENER_IDS:
            url = f"https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?formatted=false&scrIds={scr_id}&count=100"
            try:
                res = fetch_url(url)
                if res.status_code == 200:
                    quotes = res.json().get("finance", {}).get("result", [{}])[0].get("quotes", [])
                    for q in quotes:
                        sym = q.get("symbol", "")
                        price = q.get("regularMarketPrice", 999)
                        chg = q.get("regularMarketChangePercent", 0)
                        if sym.isalpha() and len(sym) <= 5 and 0.3 <= price <= 20 and chg >= 20:
                            if sym not in tickers:
                                tickers.append(sym)
            except Exception:
                continue

    return tickers[:limit]


def analyze_intraday(ticker):
    df = yf.download(ticker, period="5d", interval="5m", prepost=True, progress=False, auto_adjust=True)
    if df.empty or len(df) < 30:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert("America/New_York")
    unique_dates = sorted(set(df.index.date))
    if len(unique_dates) < 2:
        return None

    last_date = unique_dates[-1]
    prev_date = unique_dates[-2]
    prev_df = df[df.index.date == prev_date]
    day_df = df[df.index.date == last_date].copy()

    if day_df.empty or prev_df.empty:
        return None

    prev_reg = prev_df.between_time("09:30", "15:55")
    prev_close = float(prev_reg["Close"].iloc[-1]) if not prev_reg.empty else float(prev_df["Close"].iloc[-1])
    if prev_close <= 0:
        return None

    early_df = day_df.between_time("04:00", "10:30")
    reg_df = day_df.between_time("09:30", "15:55").copy()
    if early_df.empty or reg_df.empty:
        return None

    early_high = float(early_df["High"].max())
    early_high_idx = early_df["High"].idxmax()
    early_spike_pct = (early_high / prev_close - 1) * 100
    early_peak_vol = float(early_df["Volume"].max())

    if early_spike_pct < 15.0 or early_peak_vol <= 0:
        return None

    bleed_df = day_df.loc[early_high_idx:].between_time("04:00", "13:25")
    if not bleed_df.empty:
        midday_low = float(bleed_df["Low"].min())
        midday_bleed_pct = (midday_low / early_high - 1) * 100
        pre_pm_vol = float(bleed_df["Volume"].iloc[-6:].mean())
        vdu_ratio = round(pre_pm_vol / early_peak_vol, 3)
    else:
        midday_bleed_pct = 0.0
        vdu_ratio = np.nan

    day_open = float(reg_df["Open"].iloc[0])
    day_close = float(reg_df["Close"].iloc[-1])
    reg_high_time = reg_df["High"].idxmax().strftime("%H:%M")

    tp = (reg_df["High"] + reg_df["Low"] + reg_df["Close"]) / 3
    cum_vol = reg_df["Volume"].cumsum().replace(0, np.nan)
    reg_df["VWAP"] = (tp * reg_df["Volume"]).cumsum() / cum_vol

    vwap_hold_pct = round((reg_df["Close"] > reg_df["VWAP"]).mean() * 100, 1)
    green_vol = reg_df.loc[reg_df["Close"] > reg_df["Open"], "Volume"].mean()
    red_vol = reg_df.loc[reg_df["Close"] < reg_df["Open"], "Volume"].mean()
    down_up_vol_ratio = (
        round(float(red_vol / green_vol), 2)
        if (pd.notna(green_vol) and green_vol > 0 and pd.notna(red_vol))
        else np.nan
    )

    pm_df = reg_df.between_time("13:30", "15:55")
    if pm_df.empty:
        return None

    pm_entry = float(pm_df["Open"].iloc[0])
    pm_vwap = float(pm_df["VWAP"].iloc[0])
    pm_above_vwap = bool(pm_entry > pm_vwap) if pd.notna(pm_vwap) else False
    pm_mfe = (float(pm_df["High"].max()) / pm_entry - 1) * 100
    pm_mae = (float(pm_df["Low"].min()) / pm_entry - 1) * 100
    pm_close_ret = (day_close / pm_entry - 1) * 100

    return {
        "Date": str(last_date),
        "Ticker": ticker,
        "Prev_Close": round(prev_close, 2),
        "Early_High": round(early_high, 2),
        "Early_Spike_Pct": round(early_spike_pct, 1),
        "Midday_Bleed_Pct": round(midday_bleed_pct, 1),
        "VDU_Ratio": vdu_ratio,
        "Open": round(day_open, 2),
        "Close": round(day_close, 2),
        "High_Time_ET": reg_high_time,
        "VWAP_Hold_Pct": vwap_hold_pct,
        "Down_Up_Vol_Ratio": down_up_vol_ratio,
        "PM_Above_VWAP": pm_above_vwap,
        "PM_MFE_Pct": round(pm_mfe, 1),
        "PM_MAE_Pct": round(pm_mae, 1),
        "PM_Close_Pct": round(pm_close_ret, 1),
    }


def main():
    tickers = get_target_tickers(limit=30)
    print(f"스캔 대상 종목 ({len(tickers)}개): {tickers}")
    rows = []
    for t in tickers:
        try:
            res = analyze_intraday(t)
            if res:
                rows.append(res)
        except Exception as e:
            print(f"{t} 에러: {e}")

    if not rows:
        print("조건에 맞는 마이크로캡 데이터 없음.")
        return

    new_df = pd.DataFrame(rows)
    if os.path.exists(CSV_FILE):
        old_df = pd.read_csv(CSV_FILE)
        if "Early_Spike_Pct" in old_df.columns:
            combined = pd.concat([old_df, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=["Date", "Ticker"], keep="last")
        else:
            combined = new_df
    else:
        combined = new_df

    combined.to_csv(CSV_FILE, index=False)
    print(f"저장 완료: 총 {len(combined)}건 누적됨.")


if __name__ == "__main__":
    main()
