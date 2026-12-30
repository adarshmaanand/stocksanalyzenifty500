"""Analyse ONLY your shares and rank them for intraday / short-term (2-10 day) BUY setups.
Research tool, not investment advice."""
import email.utils, html, json, os, re, time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))
HEADERS = {"User-Agent": "Mozilla/5.0 (personal stock picker)"}
CAPITAL = float(os.environ.get("CAPITAL") or 100000)      # money for one trade (Rs)
RISK_PCT = float(os.environ.get("RISK_PCT") or 1)         # % of capital lost if stop is hit
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash"
MIN_TRADES = 15                                           # backtest sample needed
MIN_TURNOVER = 10e7                                       # Rs 10 crore average daily turnover
e = html.escape
TOP_N = 12                                                # long-term review size

MODES = {
    # threshold = minimum score (0-100); stop/target in ATRs; cost = assumed round trip %
    "Intraday":   {"threshold": 60, "stop": 0.75, "target": 1.5, "hold": 1,  "cost": 0.10},
    "Short term": {"threshold": 60, "stop": 1.5,  "target": 3.0, "hold": 10, "cost": 0.30},
}
WEIGHTS = {
    "Intraday": {"Momentum (MACD)": 20, "Volume surge": 25, "NR7 squeeze": 15, "Strong close": 20,
                 "Relative strength": 10, "20-day breakout": 10},
    "Short term": {"Minervini trend": 25, "Weinstein stage 2": 10, "Near 52w high (O'Neil)": 10,
                   "20-day breakout": 15, "Volume surge": 10, "Relative strength": 15,
                   "Momentum (MACD)": 5, "RSI(2) pullback (Connors)": 10},
}


# ---------------- Input ----------------
def load_symbols():
    """STOCKS env var (comma separated) wins; otherwise my_stocks.txt, one per line."""
    raw = os.environ.get("STOCKS", "").strip()
    if raw:
        names = raw.split(",")
    elif os.path.exists("my_stocks.txt"):
        with open("my_stocks.txt", encoding="utf-8-sig") as f:
            names = [line.split("#")[0] for line in f]
    else:
        names = []
    return list(dict.fromkeys(n.strip().upper() for n in names if n.strip()))


def get_json(url):
    for attempt in range(3):
        r = requests.get(url, headers=HEADERS, timeout=20)
        if r.status_code != 429:
            break
        time.sleep(10 * (attempt + 1))
    r.raise_for_status()
    return r.json()


def chart(symbol, range_, interval):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}"
           f"?range={range_}&interval={interval}&events=split")
    res = get_json(url)["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(IST))
    return df.dropna()


def resolve(name):
    """Accept an NSE symbol (RELIANCE), a Yahoo symbol (500325.BO) or a company name."""
    tries = [name] if name.endswith((".NS", ".BO")) else [name.replace(" ", "") + ".NS"]
    for attempt in range(2):
        for sym in tries:
            try:
                df = chart(sym, "2y", "1d")
                if len(df):
                    return sym, df
            except Exception:
                pass
        if attempt == 0:
            try:
                found = get_json("https://query2.finance.yahoo.com/v1/finance/search?q=" + quote(name))
                tries = [x["symbol"] for x in found.get("quotes", [])
                         if x.get("symbol", "").endswith((".NS", ".BO"))][:2]
            except Exception:
                tries = []
    return None, None


def completed_only(df, now):
    """Drop today's half-formed candle if the market has not closed."""
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 45):
        return df.iloc[:-1]
    return df


# ---------------- Indicators and strategies ----------------
def rsi(close, n):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / down.replace(0, 1e-9))


def signals(df, nifty_close):
    """True/False table: which strategy rules pass on each day (uses only past data)."""
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    s20, s50, s150, s200 = (c.rolling(n).mean() for n in (20, 50, 150, 200))
    high52, low52 = h.rolling(252, min_periods=200).max(), l.rolling(252, min_periods=200).min()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    rng = h - l
    nifty = nifty_close.copy()
    nifty.index = nifty.index.date
    nifty = pd.Series(nifty.reindex(df.index.date).ffill().values, index=df.index)
    return pd.DataFrame({
        "Minervini trend": (c > s50) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(20))
                           & (c >= 1.3 * low52) & (c >= 0.75 * high52),
        "Weinstein stage 2": (c > s150) & (s150 > s150.shift(20)),
        "Near 52w high (O'Neil)": c >= 0.9 * high52,
        "20-day breakout": c > h.rolling(20).max().shift(1),          # Turtle / Donchian
        "Volume surge": (v > 1.5 * v.rolling(20).mean().shift(1)) & (c > c.shift(1)),
        "Relative strength": c.pct_change(63) > nifty.pct_change(63),
        "Momentum (MACD)": (macd > macd.ewm(span=9, adjust=False).mean()) & (c > s20),
        "RSI(2) pullback (Connors)": (rsi(c, 2) < 10) & (c > s200),
        "NR7 squeeze": rng <= rng.rolling(7).min(),                   # Toby Crabel
        "Strong close": (c - l) / rng.replace(0, np.nan) >= 0.75,
    }).fillna(False)


def atr(df, n=14):
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()],
                   axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def score(sig, mode):
    return sum(sig[name].astype(int) * w for name, w in WEIGHTS[mode].items())


def backtest(df, sc, a, cfg):
    """Buy next day only if price crosses the signal day's high. Stop is checked before target."""
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    sc, a = sc.values, a.values
    results, i = [], 200
    while i < len(df) - cfg["hold"]:
        j = i + 1
        trigger = h[i]
        if sc[i] < cfg["threshold"] or not np.isfinite(a[i]) or h[j] < trigger \
                or o[j] > trigger + 0.5 * a[i]:                      # not triggered / gap too big
            i += 1
            continue
        entry = max(o[j], trigger)
        stop, target = entry - cfg["stop"] * a[i], entry + cfg["target"] * a[i]
        last = j + cfg["hold"] - 1
        exit_price, k = c[last], last
        for k in range(j, last + 1):
            if l[k] <= stop:
                exit_price = min(o[k], stop) if k > j else stop
                break
            if h[k] >= target:
                exit_price = max(o[k], target) if k > j else target
                break
        else:
            exit_price = c[last]
        results.append((exit_price / entry - 1) * 100 - cfg["cost"])
        i = k + 1                                                    # no overlapping trades
    if not results:
        return {"trades": 0, "win": 0.0, "avg": 0.0}
    r = np.array(results)
    return {"trades": len(r), "win": float((r > 0).mean() * 100), "avg": float(r.mean())}


# ---------------- Analysis ----------------
def analyse_stock(name, nifty_close, market_ok, now):
    sym, df = resolve(name)
    if not sym:
        return None, "symbol not found"
    df = completed_only(df, now)
    if len(df) < 260:
        return None, "less than about 1 year of history"
    if (now.date() - df.index[-1].date()).days > 6:
        return None, "price data is stale"
    sig, a = signals(df, nifty_close), atr(df)
    last, atr_now = df.iloc[-1], float(a.iloc[-1])
    turnover = float((df["close"] * df["volume"]).tail(20).mean())
    rows = []
    for mode, cfg in MODES.items():
        sc = score(sig, mode)
        bt = backtest(df, sc, a, cfg)
        entry = float(last["high"])
        stop, target = entry - cfg["stop"] * atr_now, entry + cfg["target"] * atr_now
        qty = int(min(CAPITAL * RISK_PCT / 100 / (entry - stop), CAPITAL / entry)) if atr_now > 0 else 0
        now_score = int(sc.iloc[-1])
        fails = []
        if now_score < cfg["threshold"]:
            fails.append("weak setup")
        if bt["trades"] < MIN_TRADES:
            fails.append(f"only {bt['trades']} past trades")
        elif bt["avg"] <= 0:
            fails.append("lost money in backtest")
        if turnover < MIN_TURNOVER:
            fails.append("low liquidity")
        if not market_ok:
            fails.append("Nifty below 50-day average")
        if qty < 1:
            fails.append("price too high for your risk limit")
        verdict = "BUY SETUP" if not fails else "WATCH" if now_score >= cfg["threshold"] else "AVOID"
        rows.append({"mode": mode, "symbol": sym, "score": now_score, "verdict": verdict,
                     "why": [n for n in WEIGHTS[mode] if sig[n].iloc[-1]], "fails": fails,
                     "close": float(last["close"]), "entry": entry, "stop": stop, "target": target,
                     "atr": atr_now, "qty": qty, "bt": bt, "news": [], "ai": "", "live": ""})
    return rows, ""


def live_status(row, now):
    """During market hours: has the trigger been crossed, and is price above VWAP?"""
    try:
        df = chart(row["symbol"], "1d", "5m")
        df = df[df.index.date == now.date()]
        if len(df) < 3:
            return "No live data yet"
        typical = (df["high"] + df["low"] + df["close"]) / 3
        vwap = (typical * df["volume"]).sum() / max(df["volume"].sum(), 1)
        price, first15 = df["close"].iloc[-1], df.iloc[:3]["high"].max()
        head = f"Price {price:,.2f} at {df.index[-1]:%H:%M}, VWAP {vwap:,.2f}: "
        if df["open"].iloc[0] > row["entry"] + 0.5 * row["atr"]:
            return head + "SKIP (gapped up too far)"
        if df["low"].min() <= row["stop"]:
            return head + "CANCELLED (stop level broken)"
        if price > row["entry"] + 0.5 * row["atr"]:
            return head + "MISSED (do not chase)"
        if price >= row["entry"] and price > vwap and price >= first15:
            return head + "TRIGGERED"
        return head + "WAIT"
    except Exception as ex:
        print(f"Live data failed for {row['symbol']}: {ex}")
        return "Live data unavailable"


# ---------------- News and AI risk check ----------------
def news_for(symbol):
    query = quote(f'"{symbol.split(".")[0]}" share NSE when:3d')
    try:
        r = requests.get(f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en",
                         headers=HEADERS, timeout=20)
        r.raise_for_status()
        out = []
        for item in ET.fromstring(r.content).iter("item"):
            when = email.utils.parsedate_to_datetime(item.findtext("pubDate"))
            out.append((when, item.findtext("title") or ""))
        return [t for _, t in sorted(out, reverse=True)[:5]]
    except Exception as ex:
        print(f"News failed for {symbol}: {ex}")
        return []


def ai_check(rows, notes):
    """AI may only DOWNGRADE a pick for bad news. It never upgrades or invents prices."""
    news = {r["symbol"]: r["news"] for r in rows if r["news"]}
    if not GEMINI_KEY or not news:
        notes.append("AI news check did not run; read the headlines yourself.")
        return
    prompt = ("For each Indian stock symbol below, judge only from its headlines whether there is a "
              "serious short-term risk (fraud, regulatory action, bad results, results due within days, "
              "downgrade, promoter selling, etc). Ignore headlines about other companies. Return ONLY "
              'JSON: {"SYMBOL": {"risk": true|false, "note": "max 20 words"}}\n' + json.dumps(news))
    for model in dict.fromkeys([GEMINI_MODEL, "gemini-3.5-flash-lite"]):
        try:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": GEMINI_KEY},
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"}},
                timeout=180)
            resp.raise_for_status()
            parts = resp.json()["candidates"][0]["content"]["parts"]
            verdicts = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
            for r in rows:
                v = verdicts.get(r["symbol"])
                if isinstance(v, dict):
                    r["ai"] = str(v.get("note", ""))
                    if v.get("risk") is True and r["verdict"] == "BUY SETUP":
                        r["verdict"] = "WATCH"
                        r["fails"].append("news risk")
            return
        except Exception as ex:
            print(f"Gemini {model} failed: {str(ex)[:150]}")
    notes.append("AI news check failed; read the headlines yourself.")


# ---------------- Report ----------------
def build_report(rows, notes, now, market_text):
    order = {"BUY SETUP": 0, "WATCH": 1, "AVOID": 2}
    title = f"Stock Picks - {now:%d %b %Y, %H:%M} IST"
    t = [title, market_text, ""]
    h = [f"<div style='font-family:Arial;max-width:700px;margin:auto'><h2>{e(title)}</h2><p>{e(market_text)}</p>"]
    buys = 0
    for mode in MODES:
        group = sorted((r for r in rows if r["mode"] == mode),
                       key=lambda r: (order[r["verdict"]], -r["score"], -r["bt"]["avg"]))
        picks = [r for r in group if r["verdict"] == "BUY SETUP"][:5]
        others = [r for r in group if r not in picks]
        buys += len(picks)
        head = f"{mode.upper()}: " + (", ".join(r["symbol"].split(".")[0] for r in picks) or "NO TRADE")
        t += [f"== {head} =="]
        h.append(f"<h3 style='border-bottom:2px solid #444'>{e(head)}</h3>")
        for r in picks:
            bt = r["bt"]
            lines = [f"Score {r['score']}/100: {', '.join(r['why'])}",
                     f"Buy only above {r['entry']:,.2f} | Stop {r['stop']:,.2f} | Target {r['target']:,.2f} "
                     f"| Qty {r['qty']}",
                     f"Backtest: {bt['trades']} trades, {bt['win']:.0f}% wins, "
                     f"{bt['avg']:+.2f}% average per trade after costs"]
            if r.get("latest"):
                lines.insert(0, r["latest"])
            if r["live"]:
                lines.append(r["live"])
            if r["ai"]:
                lines.append("News check: " + r["ai"])
            lines += ["- " + n for n in r["news"][:3]]
            t += [f"\n{r['symbol']}"] + lines
            h.append(f"<p><b style='color:#1a7f37'>{e(r['symbol'])}</b><br>"
                     + "<br>".join(e(x) for x in lines) + "</p>")
        if others:
            small = [f"{r['symbol'].split('.')[0]}: {r['verdict']} ({r['score']}) - "
                     f"{', '.join(r['fails']) or 'ranked below top 5'}" for r in others]
            t += ["", "Others:"] + small + [""]
            h.append("<p style='font-size:12px;color:#666'>" + "<br>".join(map(e, small)) + "</p>")
    footer = notes + [f"Capital Rs {CAPITAL:,.0f}, risk {RISK_PCT}% per trade. Intraday: exit by 3:10 PM. "
                      "Short term: exit after 10 trading days at the latest.",
                      "Automated screen, not investment advice. Past results do not guarantee profit; "
                      "SEBI found about 7 in 10 individual intraday traders lost money in FY23."]
    t += [""] + footer
    h.append("".join(f"<p style='font-size:12px;color:#9a6700'>{e(n)}</p>" for n in footer) + "</div>")
    subject = f"Stock Picks - {buys} buy setup(s) - {now:%d %b %H:%M}"
    return subject, "\n".join(h), "\n".join(t)


# ---------------- 1-3 year review ----------------
def fetch(name):
    import yfinance as yf
    for suffix in (".NS", ".BO"):
        sym = name if "." in name else name + suffix
        try:
            t = yf.Ticker(sym)
            info = t.info
            hist = t.history(period="3y")
            if info.get("quoteType") and len(hist) > 100:
                return sym, info, hist["Close"].dropna(), t
        except Exception as ex:
            print(f"{sym}: {str(ex)[:80]}")
    return None


def cagr(t, row):
    """Yearly growth of an income statement line over the years Yahoo provides."""
    try:
        s = t.income_stmt.loc[row].dropna().sort_index()
        years = (s.index[-1] - s.index[0]).days / 365.25
        if years >= 1.5 and s.iloc[0] > 0 and s.iloc[-1] > 0:
            return (s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1
    except Exception:
        pass
    return None


def evaluate(name):
    got = fetch(name)
    if not got:
        return None, "no data"
    sym, info, close, t = got
    if info["quoteType"] != "EQUITY":
        return None, "ETF/fund, no company fundamentals"
    bank = info.get("sector") == "Financial Services"
    sales, profit = cagr(t, "Total Revenue"), cagr(t, "Net Income")
    price = float(close.iloc[-1])
    avg200 = float(close.tail(200).mean())
    pe, de = info.get("trailingPE"), info.get("debtToEquity")
    # (points, label, value, pass rule). Missing data earns nothing.
    checks = [
        (15, "Sales growth a year above 10%", sales, lambda x: x > 0.10),
        (20, "Profit growth a year above 12%", profit, lambda x: x > 0.12),
        (20, "Return on equity above 15%", info.get("returnOnEquity"), lambda x: x > 0.15),
        (10, "Net margin above 8%", info.get("profitMargins"), lambda x: x > 0.08),
        (15, "P/E between 0 and 40", pe, lambda x: 0 < x < 40),
        (10, "Price above 200-day average", price / avg200 - 1, lambda x: x > 0),
    ]
    if not bank:   # debt and cash flow ratios do not mean the same for lenders
        checks += [(10, "Debt/equity below 0.8", de, lambda x: x < 80),
                   (10, "Positive operating cash flow", info.get("operatingCashflow"), lambda x: x > 0)]
    total = sum(c[0] for c in checks)
    got_pts = sum(p for p, _, v, rule in checks if v is not None and rule(v))
    missing = sum(v is None for _, _, v, _ in checks)
    pct = lambda x: "n/a" if x is None else f"{x * 100:.0f}%"
    return {
        "symbol": sym, "name": info.get("longName") or name, "sector": info.get("sector", "n/a"),
        "score": round(100 * got_pts / total), "missing": missing, "price": price, "price_date": f"{close.index[-1]:%d %b %Y}",
        "mcap_cr": (info.get("marketCap") or 0) / 1e7,
        "quarter": (f"Latest quarter to {datetime.fromtimestamp(info['mostRecentQuarter'], IST):%b %Y}: "
                    f"sales {pct(info.get('revenueGrowth'))}, profit {pct(info.get('earningsGrowth'))} year on year"
                    if info.get("mostRecentQuarter") else "Latest quarter: not available"),
        "facts": f"P/E {pe and round(pe, 1) or 'n/a'} | ROE {pct(info.get('returnOnEquity'))} | "
                 f"Sales CAGR {pct(sales)} | Profit CAGR {pct(profit)}",
        "pros": [l for _, l, v, r in checks if v is not None and r(v)],
        "cons": ["Fails: " + l for _, l, v, r in checks if v is not None and not r(v)],
        "news": [], "ai": {},
    }, ""


def long_news(company):
    out = []
    for topic in ("results OR guidance", "capex OR expansion OR order OR acquisition",
                  "SEBI OR fraud OR downgrade OR resignation"):
        query = quote(f'"{company}" ({topic}) when:30d')
        try:
            r = requests.get(f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en",
                             timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            items = [(email.utils.parsedate_to_datetime(i.findtext("pubDate")), i.findtext("title"),
                      i.findtext("link")) for i in ET.fromstring(r.content).iter("item")]
            out += sorted(items, reverse=True)[:4]
        except Exception as ex:
            print(f"News failed for {company}: {str(ex)[:80]}")
    return [(f"{d:%d %b %Y}: {title}", link) for d, title, link in out]


def ai_view(row):
    prompt = (
        "You are a cautious Indian equity analyst. Using ONLY the data and dated headlines below, assess "
        "this company for a 1-3 year holding. Do not invent numbers or plans. If headlines do not cover "
        "something, write 'not found in news'. Return ONLY JSON: "
        '{"pros": [max 3 strings], "cons": [max 3 strings], "investment_plans": "", '
        '"future_growth": "", "view": "Positive|Mixed|Negative"}\n'
        + json.dumps({k: row[k] for k in ("name", "sector", "facts", "quarter", "pros", "cons")}
                     | {"headlines": [h for h, _ in row["news"]]}))
    for model in dict.fromkeys([GEMINI_MODEL, "gemini-3.5-flash-lite"]):
        for attempt in range(2):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": GEMINI_KEY}, timeout=120,
                    json={"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}})
                r.raise_for_status()
                parts = r.json()["candidates"][0]["content"]["parts"]
                data = json.loads("".join(p.get("text", "") for p in parts if not p.get("thought")))
                return data if isinstance(data, dict) else {}
            except Exception as ex:
                print(f"Gemini {model}: {str(ex)[:100]}")
                time.sleep(30)
    return {}


def long_main():
    now = datetime.now(IST)
    rows, skipped = [], []
    for name in load_symbols():
        row, why = evaluate(name)
        if row:
            rows.append(row)
        else:
            skipped.append(f"{name} ({why})")
        time.sleep(1)
    # enough data and at least Rs 2,000 crore market value
    ok = [r for r in rows if r["missing"] <= 2 and r["mcap_cr"] >= 2000]
    top = sorted(ok, key=lambda r: (-r["score"], -r["mcap_cr"]))[:TOP_N]
    ai_on = bool(GEMINI_KEY)
    for r in top:
        r["news"] = long_news(re.sub(r"\s+(Limited|Ltd\.?)$", "", r["name"]))
        if ai_on:
            r["ai"] = ai_view(r)
            ai_on = bool(r["ai"])      # stop calling once the quota or API fails
            time.sleep(8)

    title = f"1-3 Year Stock Review - {now:%d %b %Y}"
    t = [title, f"Analysed {len(rows)} companies. Top {len(top)} by rule score (not a probability).", ""]
    h = [f"<div style='font-family:Arial;max-width:700px;margin:auto'><h2>{e(title)}</h2><p>{e(t[1])}</p>"]
    for n, r in enumerate(top, 1):
        ai = r["ai"]
        head = f"{n}. {r['name']} ({r['symbol']}) - score {r['score']}/100, AI view: {ai.get('view', 'n/a')}"
        lines = [f"Price {r['price']:,.2f} on {r['price_date']} | {r['facts']}", r["quarter"],
                 "Pros: " + "; ".join(map(str, ai.get("pros") or r["pros"])),
                 "Cons: " + ("; ".join(map(str, ai.get("cons") or r["cons"])) or "none found by these rules"),
                 "Investment plans: " + str(ai.get("investment_plans", "check news below")),
                 "Future growth: " + str(ai.get("future_growth", "check news below"))]
        t += [head] + lines + [f"- {x}" for x, _ in r["news"][:4]] + [""]
        h.append(f"<h3>{e(head)}</h3><p>" + "<br>".join(e(x) for x in lines) + "</p><ul>"
                 + "".join(f"<li><a href='{e(u or '')}'>{e(x)}</a></li>" for x, u in r["news"][:4]) + "</ul>")
    rest = sorted((r for r in rows if r not in top), key=lambda r: -r["score"])
    tail = ["Other scores: " + ", ".join(f"{r['symbol'].split('.')[0]} {r['score']}" for r in rest),
            "Skipped: " + (", ".join(skipped) or "none"),
            "Data from Yahoo Finance can be wrong or old: check company filings. Not investment advice."]
    t += tail
    h.append("".join(f"<p style='font-size:12px'>{e(x)}</p>" for x in tail) + "</div>")
    return "\n".join(t), "\n".join(h)


def main():
    now = datetime.now(IST)
    names = load_symbols()
    if not names:
        raise SystemExit("Add share symbols to my_stocks.txt or set STOCKS")
    notes, rows = [], []
    nifty = completed_only(chart("^NSEI", "2y", "1d"), now)["close"]
    market_ok = bool(nifty.iloc[-1] > nifty.tail(50).mean())
    market_text = (f"Market filter: Nifty {nifty.iloc[-1]:,.0f} is "
                   f"{'ABOVE' if market_ok else 'BELOW'} its 50-day average "
                   f"(data to {nifty.index[-1]:%d %b}).")
    for name in names:
        try:
            found, problem = analyse_stock(name, nifty, market_ok, now)
        except Exception as ex:
            found, problem = None, str(ex)[:100]
        if found:
            rows += found
        else:
            notes.append(f"{name} skipped: {problem}")
        time.sleep(0.5)

    candidates = {r["symbol"] for r in rows if r["verdict"] != "AVOID"}
    for sym in candidates:
        headlines = news_for(sym)
        for r in rows:
            if r["symbol"] == sym:
                r["news"] = headlines
    ai_check(rows, notes)

    if now.weekday() < 5 and (9, 30) <= (now.hour, now.minute) <= (15, 0):
        for r in rows:
            if r["verdict"] == "BUY SETUP":
                r["live"] = live_status(r, now)

    latest = {}
    for r in rows:
        if r["verdict"] != "AVOID":
            if r["symbol"] not in latest:
                try:
                    bar = chart(r["symbol"], "5d", "5m")
                    latest[r["symbol"]] = f"Latest price {bar['close'].iloc[-1]:,.2f} ({bar.index[-1]:%d %b %H:%M} IST)"
                except Exception as ex:
                    latest[r["symbol"]] = "Latest price unavailable"
            r["latest"] = latest[r["symbol"]]

    subject, body_html, body_text = build_report(rows, notes, now, market_text)
    try:
        long_text, long_html = long_main()
    except Exception as ex:
        long_text = f"1-3 year review failed: {str(ex)[:200]}"
        long_html = f"<p>{e(long_text)}</p>"
    body_text += "\n\n" + long_text
    body_html += long_html
    for path, content in (("picks.html", body_html), ("picks.txt", body_text), ("subject.txt", subject)):
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    print(body_text)


if __name__ == "__main__":
    main()