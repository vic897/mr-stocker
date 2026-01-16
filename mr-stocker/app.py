

import os
import textwrap
from datetime import datetime

import requests
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from groq import Groq
import gradio as gr


# =========================================================
# 🔐 Secure API key loading (NO hardcoding)
# =========================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")

if not GROQ_API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found. Please set it as an environment variable."
    )

client = Groq(api_key=GROQ_API_KEY)


# =========================================================
# Global config
# =========================================================

sentiment_analyzer = SentimentIntensityAnalyzer()

USER_PROFILE = {
    "risk_level": "medium",
    "time_horizon": "medium-term (1-3y)",
    "country": "IN",
}


# =========================================================
# Market data
# =========================================================

def get_realtime_quote(symbol: str):
    try:
        ticker = yf.Ticker(symbol)
        daily = ticker.history(period="5d")

        if daily.empty:
            return None

        latest = daily.iloc[-1]
        prev_close = daily["Close"].iloc[-2] if len(daily) >= 2 else None

        change = latest["Close"] - prev_close if prev_close else None
        pct_change = (change / prev_close * 100) if prev_close else None

        return {
            "symbol": symbol.upper(),
            "price": float(latest["Close"]),
            "open": float(latest["Open"]),
            "high": float(latest["High"]),
            "low": float(latest["Low"]),
            "prev_close": float(prev_close) if prev_close else None,
            "change": float(change) if change is not None else None,
            "percent_change": float(pct_change) if pct_change else None,
            "timestamp": latest.name.to_pydatetime(),
        }

    except Exception as e:
        print(f"Quote error: {e}")
        return None


# =========================================================
# News + sentiment
# =========================================================

def fetch_news(query: str, page_size: int = 6):
    if not NEWSAPI_KEY:
        return []

    try:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": query,
                "sortBy": "publishedAt",
                "language": "en",
                "pageSize": page_size,
                "apiKey": NEWSAPI_KEY,
            },
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json().get("articles", [])

    except Exception as e:
        print(f"News error: {e}")
        return []


def sentiment_score(text: str):
    if not text:
        return 0.0
    return sentiment_analyzer.polarity_scores(text)["compound"]


def summarize_news_for_prompt(articles):
    if not articles:
        return "No major recent news."

    lines = []
    for i, a in enumerate(articles, start=1):
        title = a.get("title", "")
        desc = a.get("description", "")
        sent = sentiment_score(f"{title}. {desc}")
        src = a.get("source", {}).get("name", "Unknown")

        lines.append(
            f"[{i}] {title} | Source: {src} | Sentiment: {sent:.2f}"
        )

    return "\n".join(lines)


# =========================================================
# Prompt + LLM
# =========================================================

SYSTEM_PROMPT = """
You are Mr. Stocker, a cautious financial analysis assistant.

You NEVER give direct buy/sell commands.
You structure responses as:
- Market snapshot
- Bullish case
- Bearish case
- Key risks
- Low-risk investor view
- High-risk trader view

Always end by stating:
"This is NOT personalized financial advice."
"""


def build_analysis_prompt(user_query, quote, news_summary, profile):
    parts = []

    parts.append("User profile:")
    parts.append(f"- Risk level: {profile['risk_level']}")
    parts.append(f"- Time horizon: {profile['time_horizon']}\n")

    parts.append("User query:")
    parts.append(user_query + "\n")

    parts.append("Market data:")
    parts.append(str(quote) if quote else "No quote data.\n")

    parts.append("Recent news:")
    parts.append(news_summary + "\n")

    parts.append(
        "Provide a balanced analysis following your system instructions."
    )

    return "\n".join(parts)


def call_groq_llm(prompt: str) -> str:
    try:
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
        )
        return resp.choices[0].message.content

    except Exception as e:
        return f"Groq API error: {e}"


# =========================================================
# Agent runner
# =========================================================

def run_mr_stocker(user_query: str, symbol: str | None):
    quote = get_realtime_quote(symbol) if symbol else None
    articles = fetch_news(symbol or user_query)
    news_summary = summarize_news_for_prompt(articles)

    prompt = build_analysis_prompt(
        user_query=user_query,
        quote=quote,
        news_summary=news_summary,
        profile=USER_PROFILE,
    )

    return call_groq_llm(prompt)


# =========================================================
# UI helpers
# =========================================================

def build_user_query_text(ticker, intent, amount, question):
    return f"""
Intent: {intent}
Ticker: {ticker}
Amount: {amount or 'Not specified'}
Question: {question or 'General outlook'}
"""


def build_better_question(goal, style, extra, ticker, horizon):
    parts = []
    if goal:
        parts.append(f"Goal: {goal}.")
    if style:
        parts.append(f"Style: {style}.")
    if horizon:
        parts.append(f"Horizon: {horizon}.")
    if ticker:
        parts.append(f"Analyze {ticker}.")
    if extra:
        parts.append(extra)
    return " ".join(parts) or "Provide a balanced analysis."


def mr_stocker_interface(
    ticker, question, intent, risk_level, time_horizon, amount
):
    USER_PROFILE["risk_level"] = risk_level
    USER_PROFILE["time_horizon"] = time_horizon

    ticker = (ticker or "").strip().upper()
    question = (question or "").strip()

    if not ticker and not question:
        return "Please provide a ticker or a question."

    user_query = build_user_query_text(
        ticker, intent, amount, question
    )

    return run_mr_stocker(user_query, ticker or None)


# =========================================================
# Gradio UI
# =========================================================

with gr.Blocks() as demo:
    gr.Markdown("## 📊 Mr. Stocker – AI Finance Agent")

    ticker = gr.Textbox(label="Ticker")
    intent = gr.Radio(
        ["buy", "sell", "hold", "analyze"],
        value="analyze",
        label="Intent",
    )

    question = gr.Textbox(label="Your question", lines=3)

    with gr.Accordion("Guided Q&A", open=False):
        goal = gr.Radio(
            ["Long-term growth", "Short-term trading", "Income"],
            label="Goal",
        )
        style = gr.Radio(
            ["Conservative", "Balanced", "Aggressive"],
            label="Style",
        )
        horizon = gr.Radio(
            ["<6 months", "6–18 months", "1–3 years", "3+ years"],
            label="Horizon",
        )
        extra = gr.Textbox(label="Extra notes", lines=2)

        gr.Button("Generate").click(
            fn=build_better_question,
            inputs=[goal, style, extra, ticker, horizon],
            outputs=[question],
        )

    risk_level = gr.Radio(["low", "medium", "high"], value="medium")
    time_horizon = gr.Radio(
        ["short-term (<1y)", "medium-term (1-3y)", "long-term (>3y)"],
        value="medium-term (1-3y)",
    )

    amount = gr.Textbox(label="Amount (optional)")

    btn = gr.Button("Ask Mr. Stocker")
    out = gr.Markdown()

    btn.click(
        fn=mr_stocker_interface,
        inputs=[ticker, question, intent, risk_level, time_horizon, amount],
        outputs=[out],
    )


demo.launch()
