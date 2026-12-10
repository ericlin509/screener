import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

st.set_page_config(page_title="台股 3H 強勢篩選 v2", layout="wide")
st.title("台股 3H K線 強勢篩選 v2（改良版）")
st.caption("改善：相對量能、K棒強度、均線確認、排除未完成K棒、評分制、並行掃描")

# ==================== 參數設定 ====================
col1, col2, col3 = st.columns(3)
with col1:
    MAX_STOCKS = st.slider("掃描數量（依成交量排序）", 50, 400, 200)
with col2:
    MIN_VOL_RATIO = st.slider("最低相對成交量倍數", 1.0, 3.0, 1.5, 0.1)
with col3:
    MIN_BODY_RATIO = st.slider("K棒實體最低比例", 0.3, 0.8, 0.5, 0.05)

force_codes = st.text_input("強制加入的股票代號（逗號分隔）", "5490,8099")
SLEEP_SEC = 0.3  # 並行後可降低
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# ==================== 取得股票清單 ====================
@st.cache_data(ttl=3600)
def get_all_stocks():
    stocks = []
    try:
        r = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", headers=HEADERS, timeout=15)
        df = pd.DataFrame(r.json())
        df = df[df["Code"].str.match(r"^\d{4}$")].copy()
        for _, row in df.iterrows():
            stocks.append({
                "Code": row["Code"],
                "Name": row["Name"],
                "Symbol": row["Code"] + ".TW",
                "Market": "上市",
                "Volume": pd.to_numeric(row.get("TradeVolume", 0), errors="coerce")
            })
    except Exception as e:
        st.warning(f"上市資料取得失敗: {e}")

    try:
        r = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes", headers=HEADERS, timeout=15)
        for item in r.json():
            code = str(item.get("SecuritiesCompanyCode", "")).strip()
            name = str(item.get("CompanyName", "")).strip()
            if code.isdigit() and len(code) == 4:
                stocks.append({
                    "Code": code,
                    "Name": name,
                    "Symbol": code + ".TWO",
                    "Market": "上櫃",
                    "Volume": pd.to_numeric(item.get("TradingShares", 0), errors="coerce")
                })
    except Exception as e:
        st.warning(f"上櫃資料取得失敗: {e}")

    if not stocks:
        return pd.DataFrame()
    return pd.DataFrame(stocks).drop_duplicates(subset=["Code"]).sort_values("Volume", ascending=False)

# ==================== 抓取資料 ====================
def fetch_1h(symbol, retries=2):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"interval": "1h", "range": "20d"}
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=10)
            if r.status_code != 200:
                time.sleep(1)
                continue
            data = r.json()
            result = data["chart"]["result"][0]
            ts = result["timestamp"]
            q = result["indicators"]["quote"][0]
            df = pd.DataFrame({
                "time": pd.to_datetime(ts, unit="s").tz_localize("UTC").tz_convert("Asia/Taipei"),
                "open": q["open"], "high": q["high"], "low": q["low"],
                "close": q["close"], "volume": q["volume"]
            }).dropna()
            return df if len(df) > 10 else None
        except:
            time.sleep(1)
    return None

def to_3h(df):
    if df is None or len(df) < 6:
        return None
    df = df.set_index("time").sort_index()
    # 排除未完成的 K 棒（當前時間段還沒走完）
    now = pd.Timestamp.now(tz="Asia/Taipei")
    df = df[df.index < now.floor("3h")]
    if len(df) < 6:
        return None
    resampled = df.resample("3h").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum"
    }).dropna()
    return resampled.reset_index() if len(resampled) >= 8 else None

def calculate_score(df3h):
    """回傳 (是否符合, 分數, 原因列表)"""
    if df3h is None or len(df3h) < 10:
        return False, 0, []

    reasons = []
    score = 0
    last = df3h.iloc[-1]

    # 1. 陽線強度
    body = abs(last["close"] - last["open"])
    range_ = last["high"] - last["low"]
    body_ratio = body / range_ if range_ > 0 else 0
    is_strong_yang = last["close"] > last["open"] and body_ratio >= MIN_BODY_RATIO

    # 2. 相對成交量
    avg_vol = df3h.iloc[-11:-1]["volume"].mean() if len(df3h) >= 11 else df3h["volume"].mean()
    vol_ratio = last["volume"] / avg_vol if avg_vol > 0 else 0
    vol_ok = vol_ratio >= MIN_VOL_RATIO

    # 3. 連續陽線
    consecutive = 0
    for i in range(1, min(6, len(df3h)+1)):
        if df3h.iloc[-i]["close"] > df3h.iloc[-i]["open"]:
            consecutive += 1
        else:
            break

    # 4. 突破高點
    lookback = min(8, len(df3h)-1)
    recent_high = df3h.iloc[-lookback-1:-1]["high"].max()
    breakout = last["close"] > recent_high

    # 5. 均線確認（簡易 5/10 均線）
    df3h["ma5"] = df3h["close"].rolling(5).mean()
    df3h["ma10"] = df3h["close"].rolling(10).mean()
    ma_ok = (last["close"] > df3h["ma5"].iloc[-1]) and (df3h["ma5"].iloc[-1] > df3h["ma10"].iloc[-1])

    # 評分
    if is_strong_yang:
        score += 25
        reasons.append("強陽線")
    if vol_ok:
        score += 30
        reasons.append(f"量能{vol_ratio:.1f}x")
    if consecutive >= 2:
        score += 15 + consecutive * 5
        reasons.append(f"{consecutive}連陽")
    if breakout:
        score += 25
        reasons.append("突破高點")
    if ma_ok:
        score += 15
        reasons.append("均線多頭")

    # 額外：三連紅吞強化版
    if consecutive >= 3 and breakout and vol_ratio >= 1.8:
        score += 20
        reasons.append("三連紅吞強化")

    hit = score >= 50 and is_strong_yang and vol_ok  # 基本門檻
    return hit, score, reasons

# ==================== 單檔處理 ====================
def process_stock(row):
    try:
        df1h = fetch_1h(row.Symbol)
        time.sleep(SLEEP_SEC)
        df3h = to_3h(df1h)
        hit, score, reasons = calculate_score(df3h)
        if hit and df3h is not None:
            last = df3h.iloc[-1]
            vol = int(last["volume"]) if pd.notna(last["volume"]) else 0
            return {
                "代號": row.Code,
                "名稱": row.Name,
                "市場": row.Market,
                "分數": score,
                "最新收盤": round(last["close"], 2),
                "成交量": f"{vol:,}",
                "符合條件": " + ".join(reasons),
                "時間": last["time"].strftime("%m-%d %H:%M"),
                "連結": f"https://tw.stock.yahoo.com/quote/{row.Code}"
            }
    except Exception:
        pass
    return None

# ==================== 主程式 ====================
if st.button("開始掃描", type="primary"):
    with st.spinner("準備股票清單..."):
        all_stocks = get_all_stocks()
        if all_stocks.empty:
            st.error("無法取得股票清單")
            st.stop()

        force_list = [c.strip() for c in force_codes.split(",") if c.strip()]
        force_df = all_stocks[all_stocks["Code"].isin(force_list)]
        top_df = all_stocks.head(MAX_STOCKS)
        stocks = pd.concat([force_df, top_df]).drop_duplicates(subset=["Code"])

    st.info(f"將掃描 {len(stocks)} 檔股票（並行模式）")

    results = []
    progress = st.progress(0)
    status = st.empty()
    completed = 0

    # 並行處理
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(process_stock, row): row for row in stocks.itertuples()}
        for future in as_completed(futures):
            completed += 1
            result = future.result()
            if result:
                results.append(result)
            progress.progress(completed / len(stocks))
            status.text(f"已完成 {completed}/{len(stocks)} 檔")

    status.empty()
    progress.empty()

    if results:
        df_result = pd.DataFrame(results).sort_values("分數", ascending=False)
        st.success(f"找到 {len(df_result)} 檔符合條件的股票")
        
        # 顯示表格
        display_df = df_result.copy()
        display_df["連結"] = display_df["連結"].apply(lambda x: f"[查看]({x})")
        st.dataframe(
            display_df[["代號", "名稱", "市場", "分數", "最新收盤", "成交量", "符合條件", "時間", "連結"]],
            use_container_width=True,
            hide_index=True,
            column_config={"連結": st.column_config.LinkColumn("Yahoo")}
        )

        # 匯出
        csv = df_result.to_csv(index=False).encode("utf-8-sig")
        st.download_button("下載 CSV", csv, "強勢股篩選結果.csv", "text/csv")
    else:
        st.warning("沒有找到符合條件的股票，可嘗試降低量能倍數或實體比例")

st.markdown("---")
st.caption("⚠️ 本工具僅供技術分析參考，不構成投資建議。資料來源為 Yahoo Finance，可能有延遲或缺漏。")