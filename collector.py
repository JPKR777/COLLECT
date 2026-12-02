import os
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup

CSV_FILE = "daily_patterns.csv"
FINVIZ_URL = "https://finviz.com/screener.ashx?v=111&f=sh_curvol_o500,sh_price_u20,sh_relvol_o2,ta_change_u15&o=-change"
YAHOO_SCREENER_IDS = ["small_cap_gainers", "day_gainers", "most_actives"]
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://finviz.com/",
}


def get_target_tickers(limit=25):
    tickers = []

    # 1순위: Finviz 스크리너
    try:
        res = requests.get(FINVIZ_URL, headers=BROWSER_HEADERS, timeout=15)
        if res.status_code == 200:
            soup = BeautifulSoup(res.text, "html.parser")
            for a in soup.find_all("a", href=True):
                if "quote.ashx?t=" in a["href"]:
                    t = a.text.strip()
                    if t.isalpha() and t.isupper() and 1 <= len(t) <= 5 and t not in tickers:
                        tickers.append(t)
    except Exception:
        pass

    # 2순위: 야후 3대 스크리너 백업 (클라우드 IP 차단 대비)
    if len(tickers) < 10:
        for scr_id in YAHOO_SCREENER_IDS:
            url = f"https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?formatted=false&scrIds={scr_id}&count=100"
            try:
                res = requests.get(url, headers=BROWSER_HEADERS, timeout=15)
                if res.status_code == 200:
                    quotes = res.json().get("finance", {}).get("result", [{}])[0].get("quotes", [])
                    for q in quotes:
                        sym = q.get("symbol", "")
                        price = q.get("regularMarketPrice", 999)
                        chg = q.get("regularMarketChangePercent", 0)
                        if sym.isalpha() and len(sym) <= 5 and 0.5 <= price <= 20 and chg >= 12:
                            if sym not in tickers:
                                tickers.append(sym)
            except Exception:
                continue

    return tickers[:limit]


def analyze_intraday(ticker):
    # 주말·휴장일 대비 5거래일 분봉 조회 후 직전 거래일과 당일 분리
    df = yf.download(ticker, period="5d", interval="5m", progress=False, auto_adjust=True)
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

    prev_close = float(prev_df["Close"].iloc[-1])
    day_open = float(day_df["Open"].iloc[0])
    day_close = float(day_df["Close"].iloc[-1])
    day_high = float(day_df["High"].max())
    high_idx = day_df["High"].idxmax()
    high_time = high_idx.strftime("%H:%M")

    # VWAP 계산
    tp = (day_df["High"] + day_df["Low"] + day_df["Close"]) / 3
    cum_vol = day_df["Volume"].cumsum().replace(0, np.nan)
    day_df["VWAP"] = (tp * day_df["Volume"]).cumsum() / cum_vol

    # 매집 vs 속임수 판별 지표 3종
    vwap_hold_pct = round((day_df["Close"] > day_df["VWAP"]).mean() * 100, 1)
    green_vol = day_df.loc[day_df["Close"] > day_df["Open"], "Volume"].mean()
    red_vol = day_df.loc[day_df["Close"] < day_df["Open"], "Volume"].mean()
    down_up_vol_ratio = (
        round(float(red_vol / green_vol), 2)
        if (pd.notna(green_vol) and green_vol > 0 and pd.notna(red_vol))
        else np.nan
    )
    post_high_low = float(day_df.loc[high_idx:]["Low"].min())
    pullback_from_high_pct = round((post_high_low / day_high - 1) * 100, 1)

    # 오후장 기준점: 13:30 ET (한국시간 겨울철 03:30 / 서머타임 02:30)
    pm_df = day_df.between_time("13:30", "16:00")
    if pm_df.empty:
        return None

    pm_entry = float(pm_df["Open"].iloc[0])
    pm_vwap = float(pm_df["VWAP"].iloc[0])
    pm_above_vwap = bool(pm_entry > pm_vwap)
    pm_mfe = (float(pm_df["High"].max()) / pm_entry - 1) * 100
    pm_mae = (float(pm_df["Low"].min()) / pm_entry - 1) * 100
    pm_close_ret = (day_close / pm_entry - 1) * 100

    return {
        "Date": str(last_date),
        "Ticker": ticker,
        "Prev_Close": round(prev_close, 2),
        "Open": round(day_open, 2),
        "High": round(day_high, 2),
        "Close": round(day_close, 2),
        "Gap_Pct": round((day_open / prev_close - 1) * 100, 1),
        "Open_to_Close_Pct": round((day_close / day_open - 1) * 100, 1),
        "High_Time_ET": high_time,
        "VWAP_Hold_Pct": vwap_hold_pct,
        "Down_Up_Vol_Ratio": down_up_vol_ratio,
        "Pullback_From_High_Pct": pullback_from_high_pct,
        "PM_Above_VWAP": pm_above_vwap,
        "PM_MFE_Pct": round(pm_mfe, 1),
        "PM_MAE_Pct": round(pm_mae, 1),
        "PM_Close_Pct": round(pm_close_ret, 1),
    }


def main():
    tickers = get_target_tickers(limit=25)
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
        print("수집된 데이터 없음.")
        return

    new_df = pd.DataFrame(rows)
    if os.path.exists(CSV_FILE):
        old_df = pd.read_csv(CSV_FILE)
        combined = pd.concat([old_df, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["Date", "Ticker"], keep="last")
    else:
        combined = new_df

    combined.to_csv(CSV_FILE, index=False)
    print(f"저장 완료: 총 {len(combined)}건 누적됨.")


if __name__ == "__main__":
    main()
