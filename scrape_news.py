import requests
import pandas as pd
import time
import os
from datetime import datetime

NEWS_API_KEY = 'your_api_key_here'  # Replace with your NewsAPI key

# Indian + Global topics
TOPICS = [
    'India news',
    'NEET India',
    'Indian election',
    'Indian economy',
    'Indian government',
    'Indian court',
    'Indian parliament',
    'Indian education',
    'Indian business',
    'Indian technology',
    'Indian health',
    'Indian sports',
    'Indian environment',
    'Indian crime',
    'Indian politics',
    'World news',
    'Global economy',
    'Science news',
    'Technology news',
    'Health news'
    'Local Headlines',
    'International Headlines',
    'Panchayat News',
    'City News',
    'Captial news',
    'Stock Market',
    'Google News',
    'Times of India',
    'NDTV', 'Aaj Tak', 'ABP News', 'Republic TV', 'India TV'
    'Nuclear India',
    'Cricket News',
    'Sports News',
    'Daily News',
    'Supreme Court',
    'High Court'
]

MAX_PAGES = 10       
PAGE_SIZE = 100      

all_articles = []

print("Fetching news from NewsAPI...")
print(f"Target: up to {MAX_PAGES * PAGE_SIZE} articles per topic")
print("=" * 50)

for topic in TOPICS:
    topic_count = 0

    for page in range(1, MAX_PAGES + 1):
        try:
            url = (
                f'https://newsapi.org/v2/everything'
                f'?q={topic}'
                f'&language=en'
                f'&pageSize={PAGE_SIZE}'
                f'&page={page}'
                f'&apiKey={NEWS_API_KEY}'
            )
            response = requests.get(url)
            data = response.json()

            # Stop if API returns error
            if data.get('status') != 'ok':
                print(f"  ⚠️ API limit reached at page {page} for: {topic}")
                break

            articles = data.get('articles', [])

            # Stop if no more articles
            if not articles:
                break

            for article in articles:
                title = article.get('title', '') or ''
                description = article.get('description', '') or ''
                content = article.get('content', '') or ''
                text = f"{title} {description} {content}".strip()

                if text and len(text) > 50:
                    all_articles.append({
                        'title': title,
                        'text': text,
                        'label': 1,  # 1 = Real
                        'date': datetime.now().strftime('%Y-%m-%d')
                    })
                    topic_count += 1

            time.sleep(0.5)  # Avoid rate limiting

        except Exception as e:
            print(f"  ❌ Error on page {page} for {topic}: {e}")
            break

    print(f"✅ {topic}: {topic_count} articles fetched")

# Remove duplicates
df = pd.DataFrame(all_articles)
df = df.drop_duplicates(subset='title')
df = df[df['text'].str.len() > 50]

# Append to existing CSV if it exists
if os.path.exists('ScrapedNews.csv'):
    existing_df = pd.read_csv('ScrapedNews.csv')
    combined_df = pd.concat([existing_df, df], ignore_index=True)
    combined_df = combined_df.drop_duplicates(subset='title')
    print(f"\n📊 Previous articles: {len(existing_df)}")
    print(f"📊 New articles added: {len(df)}")
    print(f"📊 Total articles now: {len(combined_df)}")
    combined_df.to_csv('ScrapedNews.csv', index=False)
else:
    print(f"\n📊 Total articles: {len(df)}")
    df.to_csv('ScrapedNews.csv', index=False)

print("✅ Saved as ScrapedNews.csv!")
print("Now run: python model.py to retrain!")