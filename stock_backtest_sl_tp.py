import streamlit as st
import requests
import pandas as pd
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

st.set_page_config(page_title="台股強勢股回測（含停損停利）", layout="wide")
st.title("台股強勢股回測工具（日線 + 3H + 停損停利）")
st.caption("模擬進場後遇到停損/停利的實際結果")

# ==================== 設定 ====================
mode = st.radio("回測模式", ["日線回測", "3H 回測"], horizontal=True)

col1, col2, col3 = st.columns(3)
with col1:
    STOP_LOSS = st.slider("停損 (%)", 2, 15, 6) / 100
with col2:
    TAKE_PROFIT = st.slider("停利 (%)", 5, 30, 12) / 100
with col3:
    MAX_HOLD = st.slider("最大持有根數", 3, 30, 10)

col4, col5, col6 = st.columns(3)
with col4:
    MIN_VOL_RATIO = st.slider("相對量能倍數", 1.0, 3.0, 1.5, 0.1)
with col5:
    MIN_BODY_RATIO = st.slider("K棒實體比例", 0.3, 0.8, 0.45, 0.05)
with col6:
    LOOKBACK = st.slider("突破回看根數", 5, 20, 10)

STOCKS_TO_TEST = st.slider("測試股票數量", 20, 120, 40)
HEADERS = {"User-Agent": "Mozilla/5.0"}

# ==================== 資料取得 ====================
@st.cache_data(ttl=3600)
def get_stock_list():
    stocks = []
    try:
        r = requests.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", headers=HEADERS, timeout=15)
        df = pd.DataFrame(r.json())
        df = df[df["Code"].str.match(r"^\d{4}$")].copy()
        for _, row in df.iterrows():
            stocks.append({"Code": row["Code"], "Name": row["Name"], "Symbol": row["Code"]+".TW", "Market": "上市",
                           "Volume": pd.to_numeric(row.get("TradeVolume", 0), errors="coerce")})
    except:
        pass
    try:
        r = requests.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes", headers=HEADERS, timeout=15)
        for item in r.json():
            code = str(item.get("SecuritiesCompanyCode", "")).strip()
            if code.isdigit() and len(code) == 4:
                stocks.append({"Code": code, "Name": item.get("CompanyName",""), "Symbol": code+".TWO", "Market": "上櫃",
                               "Volume": pd.to_numeric(item.get("TradingShares", 0), errors="coerce")})
    except:
        pass
    return pd.DataFrame(stocks).drop_duplicates("Code").sort_values("Volume", ascending=False)

def fetch_data(symbol, interval="1d", range_="2y"):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"interval": interval, "range": range_}
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=10)
        data = r.json()
        result = data["chart"]["result"][0]
        ts = result["timestamp"]
        q = result["indicators"]["quote"][0]
        df = pd.DataFrame({
            "time": pd.to_datetime(ts, unit="s").tz_localize("UTC").tz_convert("Asia/Taipei"),
            "open": q["open"], "high": q["high"], "low": q["low"],
            "close": q["close"], "volume": q["volume"]
        }).dropna()
        return df if len(df) > 30 else None
    except:
        return None

def to_3h(df):
    if df is None or len(df) < 10:
        return None
    df = df.set_index("time").sort_index()
    now = pd.Timestamp.now(tz="Asia/Taipei")
    df = df[df.index < now.floor("3h")]
    res = df.resample("3h").agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna()
    return res.reset_index() if len(res) >= 15 else None

# ==================== 訊號 + 停損停利模擬 ====================
def simulate_trade(df, entry_idx):
    entry_price = df.iloc[entry_idx]["open"]
    stop_price = entry_price * (1 - STOP_LOSS)
    target_price = entry_price * (1 + TAKE_PROFIT)
    
    for j in range(entry_idx, min(entry_idx + MAX_HOLD, len(df))):
        bar = df.iloc[j]
        # 先檢查停損（用低點）
        if bar["low"] <= stop_price:
            return stop_price, j - entry_idx, "停損"
        # 再檢查停利（用高點）
        if bar["high"] >= target_price:
            return target_price, j - entry_idx, "停利"
    
    # 到期未觸發，用最後收盤
    final_idx = min(entry_idx + MAX_HOLD - 1, len(df) - 1)
    return df.iloc[final_idx]["close"], MAX_HOLD, "到期"

def generate_signals(df):
    if df is None or len(df) < 25:
        return pd.DataFrame()
    df = df.copy()
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["body"] = abs(df["close"] - df["open"])
    df["range"] = (df["high"] - df["low"]).replace(0, np.nan)
    df["body_ratio"] = df["body"] / df["range"]
    df["avg_vol"] = df["volume"].rolling(10).mean()
    df["vol_ratio"] = df["volume"] / df["avg_vol"]
    
    signals = []
    for i in range(15, len(df) - MAX_HOLD - 2):
        row = df.iloc[i]
        strong_yang = (row["close"] > row["open"]) and (row["body_ratio"] >= MIN_BODY_RATIO)
        vol_ok = row["vol_ratio"] >= MIN_VOL_RATIO
        recent_high = df.iloc[i-LOOKBACK:i]["high"].max()
        breakout = row["close"] > recent_high
        ma_ok = (row["close"] > row["ma5"]) and (row["ma5"] > row["ma10"])
        
        consec = sum(1 for j in range(5) if i-j >= 0 and df.iloc[i-j]["close"] > df.iloc[i-j]["open"])
        
        if strong_yang and vol_ok and (breakout or consec >= 2) and ma_ok:
            exit_price, hold_bars, exit_reason = simulate_trade(df, i+1)
            entry_price = df.iloc[i+1]["open"]
            ret = (exit_price / entry_price - 1) * 100
            signals.append({
                "time": row["time"],
                "entry": round(entry_price, 2),
                "exit": round(exit_price, 2),
                "return_%": round(ret, 2),
                "hold_bars": hold_bars,
                "exit_reason": exit_reason,
                "vol_ratio": round(row["vol_ratio"], 2),
                "consec": consec,
                "breakout": breakout
            })
    return pd.DataFrame(signals)

def backtest_one(row, is_3h=False):
    if is_3h:
        df1h = fetch_data(row.Symbol, "1h", "30d")
        df = to_3h(df1h)
    else:
        df = fetch_data(row.Symbol, "1d", "2y")
    time.sleep(0.25)
    signals = generate_signals(df)
    if signals.empty:
        return None
    signals["代號"] = row.Code
    signals["名稱"] = row.Name
    signals["市場"] = row.Market
    return signals

# ==================== 主程式 ====================
if st.button("開始回測", type="primary"):
    is_3h = "3H" in mode
    with st.spinner("準備中..."):
        stocks = get_stock_list().head(STOCKS_TO_TEST)
    
    all_signals = []
    progress = st.progress(0)
    status = st.empty()
    
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(backtest_one, row, is_3h): row for row in stocks.itertuples()}
        for i, future in enumerate(as_completed(futures)):
            res = future.result()
            if res is not None:
                all_signals.append(res)
            progress.progress((i+1)/len(stocks))
            status.text(f"已完成 {i+1}/{len(stocks)}")
    
    status.empty()
    if not all_signals:
        st.warning("沒有產生訊號，可調低量能或實體比例")
        st.stop()
    
    df_all = pd.concat(all_signals, ignore_index=True)
    st.success(f"共產生 {len(df_all)} 筆交易")
    
    # 統計
    win = (df_all["return_%"] > 0).sum()
    total = len(df_all)
    avg_ret = df_all["return_%"].mean()
    win_rate = win / total * 100
    avg_win = df_all[df_all["return_%"] > 0]["return_%"].mean() if win > 0 else 0
    avg_loss = df_all[df_all["return_%"] <= 0]["return_%"].mean() if (total - win) > 0 else 0
    
    reason_count = df_all["exit_reason"].value_counts()
    
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("總交易數", total)
    c2.metric("勝率", f"{win_rate:.1f}%")
    c3.metric("平均報酬", f"{avg_ret:.2f}%")
    c4.metric("平均獲利 / 平均虧損", f"{avg_win:.1f}% / {avg_loss:.1f}%")
    
    st.write("出場原因分布：")
    st.write(reason_count)
    
    st.dataframe(df_all.sort_values("return_%", ascending=False), use_container_width=True, hide_index=True)
    
    csv = df_all.to_csv(index=False).encode("utf-8-sig")
    st.download_button("下載回測明細", csv, "backtest_sl_tp.csv", "text/csv")

st.markdown("---")
st.subheader("停損停利建議（短線動能策略）")
st.markdown("""
| 類型 | 建議範圍 | 說明 |
|------|----------|------|
| **停損** | 5% ~ 8% | 短線突破策略常見，太小容易被洗出，太大風險過高 |
| **停利** | 停損的 1.5 ~ 2 倍 | 例如停損 6% 則停利 9%~12%，維持正期望值 |
| **最大持有** | 5 ~ 10 根 | 避免長期套牢，動能策略不該抱太久 |
| **進階** | 移動停損 | 獲利後把停損上移到成本或突破低點 |

**實務提醒：**
- 先用回測找一組「勝率 × 平均獲利 > 平均虧損」的參數
- 實際操作時停損要機械執行，不要隨意改
- 台股短線波動大，建議搭配大盤多頭環境再進場
""")

st.caption("⚠️ 回測僅供參考，未包含手續費、滑價與流動性成本。不代表未來績效。")
st.caption("Disclaimer: I am not qualified to give Medical, Financial, or Legal advice; before applying this advice, please consult your Doctor, Lawyer, or a financial consultant.")