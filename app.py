from flask import Flask, render_template, request, jsonify
import requests
from model import predict_news

app = Flask(__name__)

NEWS_API_KEY = 'dfe6380e89844e1e8c6162c58fe1357e'  # Replace with your NewsAPI key

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    news_text = ""

    if 'file' in request.files and request.files['file'].filename != '':
        file = request.files['file']
        news_text = file.read().decode('utf-8')
    elif 'news_text' in request.form:
        news_text = request.form['news_text']

    if not news_text.strip():
        return jsonify({'error': 'No text provided'}), 400

    label, confidence = predict_news(news_text)

    return jsonify({
        'label': label,
        'confidence': round(confidence * 100, 2),
        'text_preview': news_text[:200] + '...' if len(news_text) > 200 else news_text
    })

@app.route('/search_news', methods=['POST'])
def search_news():
    data = request.get_json()
    topic = data.get('topic', '').strip()

    if not topic:
        return jsonify({'error': 'Please enter a topic to search'}), 400

    try:
        url = (
            f'https://newsapi.org/v2/everything'
            f'?q={topic}'
            f'&language=en'
            f'&pageSize=5'
            f'&apiKey={NEWS_API_KEY}'
        )
        response = requests.get(url)
        articles = response.json().get('articles', [])

        if not articles:
            return jsonify({'error': 'No articles found for this topic'}), 404

        results = []
        for article in articles:
            title = article.get('title', '') or ''
            description = article.get('description', '') or ''
            text = f"{title} {description}".strip()

            if text:
                label, confidence = predict_news(text)
                results.append({
                    'title': title,
                    'source': article.get('source', {}).get('name', 'Unknown'),
                    'url': article.get('url', '#'),
                    'label': label,
                    'confidence': round(confidence * 100, 2),
                    'description': description[:150] + '...' if len(description) > 150 else description
                })

        return jsonify({'articles': results})

    except Exception as e:
        return jsonify({'error': 'Failed to fetch news. Check your API key.'}), 500

if __name__ == '__main__':
    app.run(debug=True)