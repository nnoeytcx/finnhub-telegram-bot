import os
import asyncio
import aiohttp
from datetime import datetime, timedelta
from dotenv import load_dotenv
import json
from openai import OpenAI
import yfinance as yf
import pandas as pd
import numpy as np

load_dotenv()

# API keys
FINNHUB_KEY = os.getenv("FINNHUB_API_KEY")
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
OPENAI_KEY = os.getenv("OPEN_API_KEY")
WATCHLIST_FILE = "watchlist.json"
OFFSET_FILE = "tg_offset.txt"

def load_watchlist_from_env():
    return [x.strip().upper() for x in os.getenv("WATCHLIST", "").split(",") if x.strip()]

def load_watchlist():
    # prefer persisted file, fall back to env var
    try:
        if os.path.exists(WATCHLIST_FILE):
            with open(WATCHLIST_FILE, "r") as f:
                data = json.load(f)
                return [x.strip().upper() for x in data if isinstance(x, str) and x.strip()]
    except Exception as e:
        print("Warning: failed to load watchlist file:", e)
    return load_watchlist_from_env()

def save_watchlist(watchlist):
    try:
        with open(WATCHLIST_FILE, "w") as f:
            json.dump(list(watchlist), f)
    except Exception as e:
        print("Warning: failed to save watchlist file:", e)

WATCHLIST = load_watchlist()
INTERVAL = 900  # 15 min
SEEN_FILE = "seen.json"
import re

def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return {}
    return {}


def compute_rsi(series, period=14):
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.rolling(window=period, min_periods=period).mean()
    ma_down = down.rolling(window=period, min_periods=period).mean()
    rs = ma_up / ma_down
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(series, fast=12, slow=26, signal=9):
    exp1 = series.ewm(span=fast, adjust=False).mean()
    exp2 = series.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    sig = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - sig
    return macd, sig, hist


def compute_bollinger(series, window=20, num_std=2):
    ma = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    upper = ma + num_std * std
    lower = ma - num_std * std
    return upper, ma, lower


def compute_obv(df):
    # df must have 'Close' and 'Volume'
    obv = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
    return obv


def compute_volatility(series):
    # annualized volatility using daily returns
    returns = series.pct_change().dropna()
    vol = returns.std() * np.sqrt(252)
    return vol


def pivot_points(df):
    prev = df.shift(1)
    P = (prev['High'] + prev['Low'] + prev['Close']) / 3
    R1 = 2 * P - prev['Low']
    S1 = 2 * P - prev['High']
    R2 = P + (prev['High'] - prev['Low'])
    S2 = P - (prev['High'] - prev['Low'])
    return P, R1, S1, R2, S2


async def check_stock_profile(symbol):
    """Fetch recent price data and compute indicators, then ask the AI to format an analytic profile."""

    def fetch_and_compute(sym):
        # fetch 1 year of daily data (adjust as needed)
        df = yf.download(sym, period='1y', interval='1d', progress=False, auto_adjust=False)
        # if download returns unexpected structure or is empty, try yf.Ticker.history()
        if df is None or (hasattr(df, 'empty') and df.empty):
            # try alternative API
            t = yf.Ticker(sym)
            df = t.history(period='1y', interval='1d', actions=False, auto_adjust=False)
        if df is None or (hasattr(df, 'empty') and df.empty):
            raise ValueError("No price data found for symbol: %s (no rows)" % sym)

        # ensure it's a DataFrame
        if isinstance(df, pd.Series):
            # convert to single-row DataFrame
            df = df.to_frame().T

        # Handle MultiIndex columns returned by yfinance when multiple tickers are requested
        try:
            if hasattr(df.columns, 'nlevels') and df.columns.nlevels > 1:
                # If columns are like ('Close', 'CRML'), select the symbol column
                lvl_vals = df.columns.get_level_values(1)
                if sym in list(lvl_vals):
                    df = df.xs(sym, axis=1, level=1)
                else:
                    # Drop the top level if we can, falling back to flattening
                    try:
                        df = df.droplevel(0, axis=1)
                    except Exception:
                        df.columns = ['_'.join(map(str, c)).strip() for c in df.columns.values]
        except Exception:
            # if anything goes wrong here, keep df as-is and let the missing-column check report it
            pass

        required = {'High', 'Low', 'Close', 'Volume'}
        missing = required - set(df.columns)
        if missing:
            # try to repair common alternate column names
            alt_map = {}
            if 'Adj Close' in df.columns and 'Close' not in df.columns:
                alt_map['Close'] = 'Adj Close'
            for new, old in alt_map.items():
                df[new] = df[old]
            missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Price data for {sym} is missing columns: {sorted(list(missing))}. Available columns: {list(df.columns)}")

        # ensure Adj Close column
        if 'Adj Close' in df.columns:
            price = df['Adj Close']
        elif 'Close' in df.columns:
            price = df['Close']
        else:
            raise ValueError("Price column not found for %s" % sym)

        # compute indicators
        rsi_series = compute_rsi(price)
        rsi_s = rsi_series.dropna()
        rsi_val = float(rsi_s.iat[-1]) if not rsi_s.empty else None

        macd, macd_sig, macd_hist = compute_macd(price)
        macd_s = macd.dropna()
        macd_sig_s = macd_sig.dropna()
        macd_hist_s = macd_hist.dropna()
        macd_val = float(macd_s.iat[-1]) if not macd_s.empty else None
        macd_sig_val = float(macd_sig_s.iat[-1]) if not macd_sig_s.empty else None
        macd_hist_val = float(macd_hist_s.iat[-1]) if not macd_hist_s.empty else None

        vol = compute_volatility(price)

        upper, ma20, lower = compute_bollinger(price)
        upper_s = upper.dropna()
        ma20_s = ma20.dropna()
        lower_s = lower.dropna()
        upper_last = float(upper_s.iat[-1]) if not upper_s.empty else None
        ma20_last = float(ma20_s.iat[-1]) if not ma20_s.empty else None
        lower_last = float(lower_s.iat[-1]) if not lower_s.empty else None

        ema20_s = price.ewm(span=20, adjust=False).mean().dropna()
        ema50_s = price.ewm(span=50, adjust=False).mean().dropna()
        ema200_s = price.ewm(span=200, adjust=False).mean().dropna()
        ema20 = float(ema20_s.iat[-1]) if not ema20_s.empty else None
        ema50 = float(ema50_s.iat[-1]) if not ema50_s.empty else None
        ema200 = float(ema200_s.iat[-1]) if not ema200_s.empty else None

        try:
            obv_s = compute_obv(df).dropna()
            obv = float(obv_s.iat[-1]) if not obv_s.empty else None
        except Exception:
            obv = None

        P, R1, S1, R2, S2 = pivot_points(df)
        P_s = P.dropna()
        R1_s = R1.dropna()
        S1_s = S1.dropna()
        pivot_last = float(P_s.iat[-1]) if not P_s.empty else None
        r1_last = float(R1_s.iat[-1]) if not R1_s.empty else None
        s1_last = float(S1_s.iat[-1]) if not S1_s.empty else None

        last_price_s = price.dropna()
        if last_price_s.empty:
            raise ValueError(f"No valid price values for {sym}")
        last_close = float(last_price_s.iat[-1])

        # quick trend heuristic
        if ema20 is not None and ema50 is not None and ema200 is not None:
            if ema20 > ema50 and ema50 > ema200:
                trend = "up"
            elif ema20 < ema50 and ema50 < ema200:
                trend = "down"
            else:
                trend = "neutral"
        else:
            trend = "neutral"

        # bollinger position
        boll_pos = None
        if upper_last is not None and lower_last is not None:
            if last_close > upper_last:
                boll_pos = "above upper band"
            elif last_close < lower_last:
                boll_pos = "below lower band"
            else:
                boll_pos = "within bands"

        return {
            "symbol": sym,
            "last_close": last_close,
            "trend": trend,
            "rsi": rsi_val,
            "macd": macd_val,
            "macd_sig": macd_sig_val,
            "macd_hist": macd_hist_val,
            "volatility": float(vol) if vol is not None else None,
            "boll_upper": upper_last,
            "boll_ma20": ma20_last,
            "boll_lower": lower_last,
            "boll_pos": boll_pos,
            "ema20": ema20,
            "ema50": ema50,
            "ema200": ema200,
            "obv": obv,
            "support": s1_last,
            "resistance": r1_last,
        }

    data = await asyncio.to_thread(fetch_and_compute, symbol)

    # build prompt for AI
    prompt_lines = [
        # Request a clean, emoji-prefixed one-line-per-field profile for readability in Telegram
        f"Provide a readable stock profile with one field per line. Prefix each line with a short emoji and keep lines brief (max 10-12 words).\n",
        f"Use these labels and emoji prefixes exactly:",
        f"🔍 Stock: {data['symbol']}",
        f"📈 Trend : {data['trend']}",
        f"📊 RSI : {data['rsi']:.1f}",
        f"⚙️ MACD : {data['macd']:.4f} (sig {data['macd_sig']:.4f}, hist {data['macd_hist']:.4f})",
        f"🌪️ Volatility : {data['volatility']:.4f} (annualized)",
        f"🟦 Bollinger : last {data['last_close']:.2f} ({data['boll_pos']}) 20MA {data['boll_ma20']:.2f}",
        f"⚡ EMA 20/50 : {data['ema20']:.2f} / {data['ema50']:.2f}",
        f"⚡ EMA 50/200 : {data['ema50']:.2f} / {data['ema200']:.2f}",
        f"📚 OBV : {data['obv'] if data['obv'] is not None else 'N/A'}",
        f"🛡️ Support : {data['support'] if data['support'] is not None else 'N/A'}",
        f"🧱 Resistance : {data['resistance'] if data['resistance'] is not None else 'N/A'}",
        "\nNow, using the numeric values above, write a concise interpretation for each labeled line. Keep each line to the same label and emoji, show the numeric value followed by a brief (5-12 word) interpretation. Prefer clear, actionable language for a trader reading a Telegram alert."
    ]
    prompt = "\n".join(prompt_lines)

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=300,
        )
        text = response.choices[0].message.content.strip()
        return text
    except Exception as e:
        print("OpenAI error (check profile):", e)
        # fallback: produce a simple textual summary
        # Fallback readable profile with emojis
        lines = [
            f"🔍 Stock: {data['symbol']}",
            f"📈 Trend : {data['trend']}",
            f"📊 RSI : {data['rsi']:.1f}" if data['rsi'] is not None else "📊 RSI : N/A",
            f"⚙️ MACD : {data['macd']:.4f} (hist {data['macd_hist']:.4f})" if data['macd'] is not None else "⚙️ MACD : N/A",
            f"🌪️ Volatility : {data['volatility']:.4f}" if data['volatility'] is not None else "🌪️ Volatility : N/A",
            f"🟦 Bollinger : {data['boll_pos']} (20MA {data['boll_ma20']:.2f})" if data['boll_ma20'] is not None else "🟦 Bollinger : N/A",
            f"⚡ EMA 20/50 : {data['ema20']:.2f}/{data['ema50']:.2f}" if data['ema20'] is not None else "⚡ EMA 20/50 : N/A",
            f"🛡️ Support : {data['support']:.2f}    🧱 Resistance : {data['resistance']:.2f}" if data['support'] is not None else "🛡️ Support/Resistance : N/A",
        ]
        return "\n".join(lines)

# OpenAI client (new SDK)
client = OpenAI(api_key=OPENAI_KEY)

# Load seen articles
try:
    with open(SEEN_FILE, "r") as f:
        seen = set(json.load(f))
except:
    seen = set()


def load_offset():
    try:
        if os.path.exists(OFFSET_FILE):
            with open(OFFSET_FILE, "r") as f:
                return int(f.read().strip())
    except Exception:
        pass
    return None


def save_offset(offset):
    try:
        with open(OFFSET_FILE, "w") as f:
            f.write(str(offset))
    except Exception as e:
        print("Warning: failed to save telegram offset:", e)


async def send_telegram(message):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": message, "parse_mode": "HTML"}
    for _ in range(3):  # retry 3 times
        try:
            async with aiohttp.ClientSession() as session:
                await session.post(url, data=payload, timeout=10)
            return
        except Exception as e:
            print("Telegram send failed, retrying...", e)
            await asyncio.sleep(3)


async def send_telegram_to(chat_id, message):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": chat_id, "text": message, "parse_mode": "HTML"}
    for _ in range(3):
        try:
            async with aiohttp.ClientSession() as session:
                await session.post(url, data=payload, timeout=10)
            return
        except Exception as e:
            print("Telegram send failed, retrying...", e)
            await asyncio.sleep(3)


async def get_news(ticker):
    today = datetime.utcnow().date()
    from_date = today - timedelta(days=1)
    to_date = today
    url = f"https://finnhub.io/api/v1/company-news?symbol={ticker}&from={from_date}&to={to_date}&token={FINNHUB_KEY}"
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            if resp.status == 200:
                return await resp.json()
    return []


async def poll_telegram_commands():
    """Poll Telegram getUpdates and process /addwatchlist commands.

    Replies to the same chat where the command came from. Persists watchlist changes.
    """
    last_update = load_offset()
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates"
    print("🤖 Telegram command poller started")
    while True:
        try:
            params = {"timeout": 10}
            if last_update is not None:
                params["offset"] = last_update + 1
            async with aiohttp.ClientSession() as session:
                async with session.get(url, params=params, timeout=20) as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        for update in data.get("result", []):
                            last_update = update.get("update_id", last_update)
                            save_offset(last_update)
                            # process message
                            msg = update.get("message") or update.get("edited_message")
                            if not msg:
                                continue
                            text = msg.get("text", "")
                            chat = msg.get("chat", {})
                            chat_id = chat.get("id")
                            from_user = msg.get("from", {})
                            username = from_user.get("username") or from_user.get("first_name")
                            if not text:
                                continue
                            # handle /addwatchlist command
                            if text.strip().lower().startswith("/addwatchlist"):
                                parts = text.split(None, 1)
                                if len(parts) < 2 or not parts[1].strip():
                                    await send_telegram_to(chat_id, "Usage: /addwatchlist SYMBOL or multiple comma-separated SYMBOLS")
                                    continue
                                raw = parts[1]
                                # allow comma or space separated
                                candidates = [s.strip().upper() for s in re.split(r"[,\s]+", raw) if s.strip()]
                                added = []
                                already = []
                                for sym in candidates:
                                    if sym in WATCHLIST:
                                        already.append(sym)
                                    else:
                                        WATCHLIST.append(sym)
                                        added.append(sym)
                                if added:
                                    save_watchlist(WATCHLIST)
                                reply = ""
                                if added:
                                    reply += f"Added to watchlist: {', '.join(added)}.\n"
                                if already:
                                    reply += f"Already in watchlist: {', '.join(already)}.\n"
                                if not reply:
                                    reply = "No valid symbols found to add."
                                await send_telegram_to(chat_id, reply)
                            elif text.strip().lower().startswith("/removewatchlist"):
                                parts = text.split(None, 1)
                                if len(parts) < 2 or not parts[1].strip():
                                    await send_telegram_to(chat_id, "Usage: /removewatchlist SYMBOL or multiple comma-separated SYMBOLS")
                                    continue
                                raw = parts[1]
                                candidates = [s.strip().upper() for s in re.split(r"[,\s]+", raw) if s.strip()]
                                removed = []
                                not_found = []
                                for sym in candidates:
                                    if sym in WATCHLIST:
                                        try:
                                            WATCHLIST.remove(sym)
                                            removed.append(sym)
                                        except ValueError:
                                            not_found.append(sym)
                                    else:
                                        not_found.append(sym)
                                if removed:
                                    save_watchlist(WATCHLIST)
                                reply = ""
                                if removed:
                                    reply += f"Removed from watchlist: {', '.join(removed)}.\n"
                                if not_found:
                                    reply += f"Not found in watchlist: {', '.join(not_found)}.\n"
                                if not reply:
                                    reply = "No valid symbols found to remove."
                                await send_telegram_to(chat_id, reply)
                            elif text.strip().lower().startswith("/listwatchlist"):
                                if WATCHLIST:
                                    await send_telegram_to(chat_id, f"Current watchlist: {', '.join(WATCHLIST)}")
                                else:
                                    await send_telegram_to(chat_id, "Watchlist is empty.")
                            elif text.strip().lower().startswith("/check"):
                                parts = text.split(None, 1)
                                if len(parts) < 2 or not parts[1].strip():
                                    await send_telegram_to(chat_id, "Usage: /check SYMBOL")
                                    continue
                                sym = parts[1].strip().upper()
                                await send_telegram_to(chat_id, f"Checking {sym} — retrieving indicators...")
                                try:
                                    profile = await check_stock_profile(sym)
                                    await send_telegram_to(chat_id, profile)
                                except Exception as e:
                                    await send_telegram_to(chat_id, f"Error checking {sym}: {e}")
        except Exception as e:
            print("Telegram poller error:", e)
        await asyncio.sleep(2)


async def analyze_impact_sentiment(title, summary):
    prompt = f"""
Rate the impact and sentiment of this stock news on a scale 0-5 (0=very low, 5=very high).
Title: {title}
Summary: {summary}
Respond ONLY with JSON like: {{"impact": number, "sentiment": number}}
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"user","content":prompt}],
            temperature=0
        )
        text = response.choices[0].message.content.strip()
        data = extract_json(text)
        return data.get("impact", 0), data.get("sentiment", 0)
    except Exception as e:
        print("OpenAI error:", e)
        return 0, 0


async def generate_price_summary(title, summary, ticker, impact, sentiment):
    """Generate a short analytic price-impact summary using the AI model.

    The model should read the title and summary and produce a concise 1-2 sentence analysis
    describing: direction (up/down/neutral), estimated magnitude (small/moderate/large), an
    expected timeframe (minutes/hours/days/weeks), and a confidence percentage (e.g. 70%).
    Keep output plain text, no JSON, and max 2 sentences suitable for a Telegram message.
    Falls back to simple heuristics on error.
    """
    prompt = f"""
You are an experienced market analyst. Read the news title and summary below and use the provided impact and sentiment scores only as context.

Produce a concise 1-2 sentence analysis that answers: (1) what direction the news is likely to push the stock price (up/down/neutral), (2) an estimated magnitude (small/moderate/large), (3) a likely timeframe for the move (minutes/hours/days/weeks), and (4) a confidence level as a percent. Use plain English, no lists or JSON, and keep to at most two sentences appropriate for a Telegram alert.

Ticker: {ticker}
Title: {title}
Summary: {summary}
Impact (0-5): {impact}
Sentiment (0-5): {sentiment}

Example output (do NOT include these labels): "Likely up moderately over the next 1-3 days due to strong earnings guidance; confidence 75%."
"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=120,
        )
        text = response.choices[0].message.content.strip()
        return text
    except Exception as e:
        print("OpenAI error (price summary):", e)
        # fallback: produce a short heuristic analysis
        if impact >= 4 and sentiment >= 4:
            return "Likely up moderately in the short-to-medium term; confidence ~70%."
        elif impact >= 3:
            return "Possible price movement (small to moderate); monitor for follow-up news; confidence ~55%."
        elif sentiment <= 2:
            return "Potential downward pressure, likely small, watch for confirmations; confidence ~60%."
        else:
            return "Low expected impact; no immediate price change anticipated; confidence ~50%."


def format_message(article, ticker, impact, sentiment, price_summary):
    title = article.get("headline", "")
    url = article.get("url", "")

    # Convert 0-5 impact/sentiment into star emojis
    impact_stars = "⭐" * int(round(impact))
    sentiment_stars = "💖" * int(round(sentiment))

    # Emoji indicator for quick glance
    trend_emoji = "🔺" if sentiment > 3 else ("🔻" if sentiment < 2 else "⚪️")

    msg = f"{trend_emoji} <b>{title}</b>\n"
    msg += f"<i>Ticker:</i> {ticker}\n"
    msg += f"<i>Impact:</i> {impact_stars} ({impact}/5) | <i>Sentiment:</i> {sentiment_stars} ({sentiment}/5)\n"
    msg += f"<i>Price summary:</i> {price_summary}\n"
    msg += f"🔗 {url}"
    return msg



async def handle_article(article, ticker):
    article_id = article.get("id")
    title = article.get("headline", "").strip()
    summary = article.get("summary", "").strip()
    if not title and not summary:
        print(f"⏩ Skipping article {article_id} (empty)")
        return

    print(f"📰 Analyzing article: {title} (ID: {article_id})")
    impact, sentiment = await analyze_impact_sentiment(title, summary)
    print(f"⭐ Impact: {impact}/5, Sentiment: {sentiment}/5")

    if impact >= 3:
        # generate concise AI price summary and include in message
        price_summary = await generate_price_summary(title, summary, ticker, impact, sentiment)
        msg = format_message(article, ticker, impact, sentiment, price_summary)
        await send_telegram(msg)
        print(f"✅ Sent to Telegram: {title}")
    else:
        print(f"⏩ Skipping article {article_id} (low impact)")

    seen.add(article_id)
    with open(SEEN_FILE, "w") as f:
        json.dump(list(seen), f)


async def process_ticker(ticker):
    print(f"🔍 Checking ticker: {ticker}")
    articles = await get_news(ticker)
    print(f"📄 Found {len(articles)} articles for {ticker}")

    for a in articles[:5]:  # last 5 articles per ticker
        article_id = a.get("id")
        if article_id in seen:
            print(f"⏩ Skipping article {article_id} (already seen)")
            continue

        await handle_article(a, ticker)   # await sequentially
        await asyncio.sleep(5)            # <-- 5 sec delay between GPT calls



async def main():
    print("🚀 Bot started")
    await send_telegram("🚀 Finnhub Stock News Bot started!")
    # start telegram command poller in background
    asyncio.create_task(poll_telegram_commands())
    while True:
        try:
            print(f"⏰ Checking all tickers at {datetime.utcnow()} UTC")
            await asyncio.gather(*(process_ticker(t) for t in WATCHLIST))
            print(f"💤 Sleeping for {INTERVAL} seconds\n")
            await asyncio.sleep(INTERVAL)
        except Exception as e:
            print(f"⚠️ Exception: {e}")
            await send_telegram(f"⚠️ Error: {e}")
            await asyncio.sleep(60)


if __name__ == "__main__":
    asyncio.run(main())
