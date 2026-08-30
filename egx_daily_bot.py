import os
import json
import requests
import feedparser
import yfinance as yf
from newspaper import Article
from google import genai
from google.genai import types

# ==================== CONFIGURATION ====================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

client = genai.Client(api_key=GEMINI_API_KEY)
# =======================================================

def send_telegram_alert(message: str) -> bool:
    """Dispatches HTML-formatted alert directly to Telegram."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": False
    }
    response = requests.post(url, json=payload, timeout=10)
    
    if response.status_code != 200:
        print(f"Telegram API Error: {response.text}")
        return False
    return True

def get_egx_price(ticker: str):
    """Retrieves current/closing price on the Egyptian Exchange."""
    try:
        stock = yf.Ticker(f"{ticker}.CA")
        hist = stock.history(period="1d")
        if not hist.empty:
            return round(float(hist['Close'].iloc[-1]), 2)
    except Exception:
        pass
    return "N/A"

def fetch_top_news_articles(rss_url: str, limit: int = 3):
    """Parses RSS feeds and extracts full body text from source articles."""
    feed = feedparser.parse(rss_url)
    articles = []
    
    for entry in feed.entries[:limit]:
        try:
            art = Article(entry.link)
            art.download()
            art.parse()
            if len(art.text.strip()) > 100:
                articles.append({
                    "title": entry.title,
                    "url": entry.link,
                    "text": art.text
                })
        except Exception:
            continue
    return articles

def analyze_article_with_llm(article_text: str) -> dict:
    """Uses Gemini to evaluate Egyptian corporate developments into structured metrics."""
    prompt = f"""
    You are an investment analyst specializing in the Egyptian Exchange (EGX).
    Analyze this financial news article and extract details into a JSON object with:
    - "is_relevant_deal": boolean (true if M&A, earnings surge, dividend, stake sale, capital increase, or strategic contract)
    - "target_ticker": Official EGX ticker symbol (e.g. COMI, TMGH, ETEL, HRHO, EAST, SWDY, MFPC) or "N/A"
    - "company_name": Name of the Egyptian company
    - "event_type": Type of event (e.g., Acquisition, Dividend, Capital Increase, Stake Sale)
    - "valuation_or_size": Deal valuation, stake percentage, or financial figure (or "N/A")
    - "summary": 2 concise sentences explaining the strategic impact
    - "sentiment_score": Integer from 1 to 10 (10 = extremely bullish catalyst)
    - "actionable_takeaway": 1 actionable sentence on key price levels or operational metrics to track

    Article Content:
    {article_text}
    """
    
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )
    return json.loads(response.text)

def run_pipeline():
    rss_feed = "https://dailynewsegypt.com/category/business/feed/"
    
    print("Scraping latest EGX financial articles...")
    articles = fetch_top_news_articles(rss_feed, limit=3)
    
    for item in articles:
        print(f"Processing: {item['title']}")
        analysis = analyze_article_with_llm(item['text'])
        
        # Filter out general non-deal or non-catalyst news
        if not analysis.get("is_relevant_deal"):
            continue
            
        ticker = analysis.get("target_ticker", "N/A")
        price = get_egx_price(ticker) if ticker != "N/A" else "N/A"
        
        message = (
            f"🚨 <b>EGX Deal Alert: {analysis.get('company_name')}</b>\n"
            f"━━━━━━━━━━━━━━━━━━━\n"
            f"📌 <b>Ticker:</b> <code>{ticker}</code> | <b>Market Price:</b> <code>{price} EGP</code>\n"
            f"💼 <b>Type:</b> {analysis.get('event_type')}\n"
            f"💰 <b>Deal Size/Valuation:</b> {analysis.get('valuation_or_size')}\n"
            f"📊 <b>Sentiment Score:</b> <code>{analysis.get('sentiment_score')}/10</code>\n\n"
            f"📝 <b>Summary:</b>\n{analysis.get('summary')}\n\n"
            f"🎯 <b>What to look at:</b>\n{analysis.get('actionable_takeaway')}\n\n"
            f"<a href='{item['url']}'>Source Article</a>"
        )
        
        delivered = send_telegram_alert(message)
        print(f"-> Alert delivered to Telegram: {delivered}")

if __name__ == "__main__":
    run_pipeline()
