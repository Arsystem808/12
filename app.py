
import streamlit as st
from openai import OpenAI
import pandas as pd, numpy as np, os, sys, pathlib, requests, datetime as dt, re, time

st.set_page_config(page_title="CapIntel AI (GPT-5 • Polygon ONLY V2)", layout="centered")
st.title("CapIntel AI (GPT-5 • Polygon ONLY V2)")

ROOT = pathlib.Path(__file__).parent

with st.sidebar:
    st.header("Диагностика")
    oa_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    poly_key = st.secrets.get("POLYGON_API_KEY", os.getenv("POLYGON_API_KEY", ""))
    st.write("OpenAI ключ:", "OK" if oa_key else "нет")
    st.write("Polygon ключ:", "OK" if poly_key else "нет (обязателен)")
    st.write("Python:", sys.version.split()[0])
    st.caption("Источник данных: только Polygon.io (агрегированные свечи). Принимаем status=OK/DELAYED.")

def norm_symbol(raw: str) -> str:
    """
    Примеры:
      'QQQ' -> 'QQQ' (equity/ETF)
      'BTC/USDT' -> 'X:BTCUSD'
      'BTCUSDT'  -> 'X:BTCUSD'
      'BTC-USD'  -> 'X:BTCUSD'
      'X:BTCUSD' -> 'X:BTCUSD'
    """
    s = (raw or "").strip().upper()
    if not s:
        return s
    if s.startswith("X:"):
        return s
    # крипта в популярных форматах
    s = s.replace("-", "").replace("/", "")
    # если оканчивается на USDT/ USD -> приводим к USD
    if s.endswith("USDT"):
        base = s[:-4]
        return f"X:{base}USD"
    if s.endswith("USD"):
        base = s[:-3]
        return f"X:{base}USD"
    # если типичный equity/ETF (буквы/точка), оставляем как есть
    if re.fullmatch(r"[A-Z][A-Z0-9\.]{0,9}", s):
        return s
    return s  # отдаём как есть

def polygon_aggs(symbol: str, multiplier: int, timespan: str, start: dt.date, end: dt.date, api_key: str, retries: int = 3):
    url = f"https://api.polygon.io/v2/aggs/ticker/{symbol}/range/{multiplier}/{timespan}/{start:%Y-%m-%d}/{end:%Y-%m-%d}"
    params = {"adjusted": "true", "sort": "asc", "limit": 50000, "apiKey": api_key}
    s = requests.Session()
    last_err = None
    for attempt in range(retries):
        try:
            r = s.get(url, params=params, timeout=30)
            r.raise_for_status()
            js = r.json()
            status = js.get("status")
            results = js.get("results", [])
            if status in ("OK","DELAYED") and results:
                df = pd.DataFrame(results)
                df["Date"] = pd.to_datetime(df["t"], unit="ms")
                df = df.set_index("Date").sort_index()
                df = df.rename(columns={"o":"Open","h":"High","l":"Low","c":"Close"})
                return df[["Open","High","Low","Close"]], status
            last_err = f"status={status}, results_len={len(results)}"
        except Exception as e:
            last_err = str(e)
        time.sleep(0.7*(attempt+1))
    raise RuntimeError(f"Polygon пусто/ошибка: {last_err}")

@st.cache_data(ttl=300, show_spinner=False)
def load_history_polygon(symbol: str, horizon: str, api_key: str):
    if not api_key:
        raise RuntimeError("Нет POLYGON_API_KEY")
    today = dt.date.today()
    if horizon == "Трейд (1-5 дней)":
        # 60m свечи: сначала 21 день, если пусто — 30 дней, потом фолбэк на дневки
        for days in (21, 30):
            start = today - dt.timedelta(days=days)
            try:
                df, status = polygon_aggs(symbol, 60, "minute", start, today, api_key)
                if not df.empty:
                    return df, f"Polygon 60m {days}d ({status})"
            except Exception:
                pass
        # fallback на дневки
        start = today - dt.timedelta(days=120)
        df, status = polygon_aggs(symbol, 1, "day", start, today, api_key)
        return df, f"Polygon 1d 120d ({status})"
    elif horizon == "Среднесрок (1-4 недели)":
        start = today - dt.timedelta(days=180)
        df, status = polygon_aggs(symbol, 1, "day", start, today, api_key)
        return df, f"Polygon 1d 180d ({status})"
    else:
        start = today - dt.timedelta(days=540)
        df, status = polygon_aggs(symbol, 1, "day", start, today, api_key)
        return df, f"Polygon 1d 540d ({status})"

def prev_period_hlc(df: pd.DataFrame, scale: str):
    if scale == "day":
        prev = df.iloc[-2]
    elif scale == "week":
        prev = df.resample("W").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    elif scale == "month":
        prev = df.resample("M").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    elif scale == "year":
        prev = df.resample("Y").agg({"High":"max","Low":"min","Close":"last"}).dropna().iloc[-2]
    else:
        prev = df.iloc[-2]
    return float(prev["High"]), float(prev["Low"]), float(prev["Close"])

def fib_pivots_from_prev(H, L, C):
    P = (H + L + C) / 3.0
    R = (H - L)
    R1 = P + 0.382 * R
    R2 = P + 0.618 * R
    R3 = P + 1.000 * R
    S1 = P - 0.382 * R
    S2 = P - 0.618 * R
    S3 = P - 1.000 * R
    return P, R1, R2, R3, S1, S2, S3

def atr(df: pd.DataFrame, period: int = 14) -> float:
    hi = df["High"]; lo = df["Low"]; cl = df["Close"]
    tr = pd.concat([(hi - lo), (hi - cl.shift()).abs(), (lo - cl.shift()).abs()], axis=1).max(axis=1)
    v = tr.rolling(period).mean().dropna()
    return float(v.iloc[-1]) if len(v)>0 else float(tr.mean())

def heikin_ashi_close(df: pd.DataFrame) -> pd.Series:
    return (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0

def macd_hist(close: pd.Series) -> pd.Series:
    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    macd_line = exp1 - exp2
    signal = macd_line.ewm(span=9, adjust=False).mean()
    return macd_line - signal

def sign_streak(series: pd.Series):
    s = np.sign(series.dropna())
    if len(s)==0: return 0
    last = s.iloc[-1]; k=0
    for v in reversed(s.values):
        if v==last and v!=0: k+=1
        else: break
    return int(k*(1 if last>0 else -1))

def pick_targets(direction, piv, horizon, price_now):
    hz = horizon if horizon!="Авто (ИИ выберет)" else "Среднесрок (1-4 недели)"
    P,R1,R2,R3,S1,S2,S3 = piv
    width = abs((R1 - P)) + abs((P - S1))
    if width == 0: width = abs(R3 - S3) if (R3 and S3) else max(1.0, P*0.05)
    width /= 2.0
    ext_up1 = P + 1.272*width; ext_up2 = P + 1.618*width
    ext_dn1 = P - 1.272*width; ext_dn2 = P - 1.618*width
    need = {"Трейд (1-5 дней)":0.012, "Среднесрок (1-4 недели)":0.06, "Долгосрок (1-6 месяцев)":0.12}[hz]
    if direction=="LONG":
        cands = sorted({x for x in [R1,R2,R3,ext_up1,ext_up2] if x and x>price_now})
    else:
        cands = sorted({x for x in [S1,S2,S3,ext_dn1,ext_dn2] if x and x<price_now}, reverse=True)
    use = [x for x in cands if abs(x-price_now)/max(price_now,1e-6) >= need] or cands
    if not use: return None, None
    return (use[0], use[1] if len(use)>1 else use[0])

def make_plan(price_now, horizon, piv, df):
    hz = horizon if horizon!="Авто (ИИ выберет)" else "Среднесрок (1-4 недели)"
    P,R1,R2,R3,S1,S2,S3 = piv
    ha_len = sign_streak(heikin_ashi_close(df).diff())
    macd_len = sign_streak(macd_hist(df["Close"]))
    overext = (hz!="Трейд (1-5 дней)" and ha_len>=4 and macd_len>=4 and price_now>=R1)
    atr_k = {"Трейд (1-5 дней)":1.0, "Среднесрок (1-4 недели)":1.7, "Долгосрок (1-6 месяцев)":2.3}[hz]
    curr_atr = atr(df)

    if overext or price_now>=R2:
        base="SHORT"; entry=max(R2, price_now); tp1,tp2=pick_targets("SHORT",piv,horizon,price_now); sl=entry+atr_k*curr_atr
        alt="LONG"; alt_entry=min(P,price_now); alt_t1,alt_t2=pick_targets("LONG",piv,horizon,price_now); alt_sl=alt_entry-atr_k*curr_atr
    elif price_now<=S2:
        base="LONG"; entry=min(P, price_now); tp1,tp2=pick_targets("LONG",piv,horizon,price_now); sl=entry-atr_k*curr_atr
        alt="SHORT"; alt_entry=max(R2,price_now); alt_t1,alt_t2=pick_targets("SHORT",piv,horizon,price_now); alt_sl=alt_entry+atr_k*curr_atr
    else:
        base="WAIT"; entry=tp1=tp2=sl=None
        alt="LONG"; alt_entry=min(P,price_now); alt_t1,alt_t2=pick_targets("LONG",piv,horizon,price_now); alt_sl=alt_entry-atr_k*curr_atr

    def r2(x):
        try: return None if x is None else round(float(x),2)
        except: return None
    return {k:(r2(v) if isinstance(v,(int,float)) else v) for k,v in {
        "base_action":base, "entry":entry, "tp1":tp1, "tp2":tp2, "sl":sl,
        "alt_action":alt, "alt_entry":alt_entry, "alt_tp1":alt_t1, "alt_tp2":alt_t2, "alt_sl":alt_sl
    }.items()}

def auto_horizon(df):
    if len(df) < 60: return "Среднесрок (1-4 недели)", "данных мало"
    year = df.tail(252)
    rng = year["Close"].max() - year["Close"].min()
    pos = (df["Close"].iloc[-1] - year["Close"].min()) / max(rng,1e-6)
    vol = (df["Close"].pct_change().tail(20).std())
    if pos>0.9 or pos<0.1:
        return "Долгосрок (1-6 месяцев)", "близко к краю годового диапазона"
    if vol>0.02:
        return "Трейд (1-5 дней)", "волатильность повышена"
    return "Среднесрок (1-4 недели)", "умеренная волатильность"

raw_symbol = st.text_input("Тикер (пример: QQQ, AAPL, X:BTCUSD, BTCUSDT, BTC/USD):", value="", key="sym")
symbol = norm_symbol(raw_symbol)
horizon = st.selectbox("Горизонт:", ["Авто (ИИ выберет)","Трейд (1-5 дней)", "Среднесрок (1-4 недели)", "Долгосрок (1-6 месяцев)"], key="hz")
go = st.button("Проанализировать", key="go")

if go and symbol:
    try:
        poly_key = st.secrets.get("POLYGON_API_KEY", os.getenv("POLYGON_API_KEY", ""))
        if not poly_key: st.error("Нет POLYGON_API_KEY в secrets."); st.stop()
        df_pre, src_pre = load_history_polygon(symbol, "Среднесрок (1-4 недели)", poly_key)
        _hz = horizon
        if horizon == "Авто (ИИ выберет)":
            _hz, reason = auto_horizon(df_pre)
            st.info(f"Автовыбор горизонта: **{_hz}** ({reason})")
        df, src = load_history_polygon(symbol, _hz, poly_key)
        st.caption(f"Источник: {src} | строк: {len(df)} | период: {df.index.min().date()} → {df.index.max().date()}")
    except Exception as e:
        st.error(f"Ошибка загрузки с Polygon: {e}"); st.stop()

    price = float(df['Close'].iloc[-1])
    scale = "week" if _hz=="Трейд (1-5 дней)" else ("month" if _hz=="Среднесрок (1-4 недели)" else "year")
    try:
        H,L,C = prev_period_hlc(df, scale)
    except Exception:
        H,L,C = float(df["High"].iloc[-20:].max()), float(df["Low"].iloc[-20:].min()), float(df["Close"].iloc[-2])
    piv = fib_pivots_from_prev(H,L,C)
    plan = make_plan(price, _hz, piv, df)

    def v(x): return "" if x in (None,"None") else str(x)
    main_label = "WAIT" if plan["base_action"]=="WAIT" else ("Лонг" if plan["base_action"]=="LONG" else "Шорт")
    alt_label  = "лонг" if plan["alt_action"]=="LONG" else "шорт"

    user_text = f"""
Результат анализа: {symbol} — {_hz}

Видится мне, что рынок слегка вымотан последним движением — ходы становятся короче.

Рекомендация: {main_label}
{"→ Вход сейчас не даёт преимущества — ждём область возобновления спроса." if plan['base_action']=="WAIT" else ""}
{"→ Лонг: набор от " + v(plan['entry']) + ", ориентиры " + v(plan['tp1']) + " / " + v(plan['tp2']) + ", защита " + v(plan['sl']) + "." if plan['base_action']=="LONG" else ""}
{"→ Шорт: работа от " + v(plan['entry']) + ", цели " + v(plan['tp1']) + " / " + v(plan['tp2']) + ", защита выше " + v(plan['sl']) + "." if plan['base_action']=="SHORT" else ""}

Альтернатива: {alt_label}
→ вход около {v(plan['alt_entry'])}, цели {v(plan['alt_tp1'])} / {v(plan['alt_tp2'])}, защита {v(plan['alt_sl'])}.
"""

    oa_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    text = None; err = None
    if oa_key:
        try:
            client = OpenAI(api_key=oa_key)
            resp = client.chat.completions.create(
                model="gpt-5",
                messages=[
                    {"role":"system","content":"Пиши как опытный трейдер Арсен; без раскрытия методик, только цены и действия. Никаких слов про индикаторы."},
                    {"role":"user","content":user_text}
                ],
                max_completion_tokens=700
            )
            text = (resp.choices[0].message.content or "").strip()
        except Exception as e:
            err = f"GPT ошибка: {e}"
    if not text:
        text = user_text + ("" if not err else f"\n\n({err})")

    st.markdown(f"### {symbol} — текущая цена: ${round(price,2)}")
    st.markdown("### Результат:")
    st.write(text)

    with st.expander("Диагностика"):
        st.write({"rows": len(df), "period": f"{df.index.min().date()} → {df.index.max().date()}", "source": src})
        st.write({"plan": plan})
