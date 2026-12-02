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
# Finviz: 마이크로캡($300M 이하), 거래량 50만 이상, 주가 $20 이하, 상승률 +20% 이상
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

    # 1순위: Finviz 마이크로캡 급등 스크리너 (curl_cffi로 403 차단 우회)
    try:
        res = fetch_url(FINVIZ_URL)
        if res.status_code == 200:
            soup = BeautifulSoup(res.text, "html.parser")
            for a in soup.find_all("a", href=True):
                if "quote.ashx?t=" in a["href"]:
                    t = a.text.strip()
                    if t.isalpha() and t.isupper() and 1 <= len(t) <= 5 and t not in tickers:
                        tickers.append(t)
        else:
            print(f"[알림] Finviz 응답 코드 {res.status_code} -> 야후 백업 병행")
    except Exception as e:
        print(f"[알림] Finviz 연결 예외 ({e}) -> 야후 백업 병행")

    # 2순위: 야후 3대 스크리너 백업 (상승률 +20% 이상)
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
    # prepost=True로 프리장(04:00~09:30 ET) 폭등 및 본장 흘러내림까지 전체 추적
    df = yf.download(ticker, period="5d", interval="5m", prepost=True, progress=False, auto_adjust=True)
    if df.empty or len(df) < 30:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = df.index.tz_convert("America/New_York")
    unique_dates = sorted(set(
