# app.py - Production-optimized Flask API

from flask import Flask, request, jsonify, g
from flask import render_template
from transformers import pipeline
from functools import lru_cache
import hashlib
import time
import logging

# Configure logging
logging.basicConfig(
	level=logging.INFO,
	format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Load model once at startup
logger.info("Loading sentiment analysis model...")
classifier = pipeline('sentiment-analysis')
logger.info("Model loaded successfully!")

# Simple in-memeory cache for demo (use Redis in production)
cache = {}
CACHE_MAX_SIZE = 1000

def get_cache_key(text: str) -> str:
	"""Create a hash key for cachingi"""
	return hashlib.md5(text.lower().strip().encode()).hexdigest()

def get_cached_result(text: str):
	"""Get result from cache if exists"""
	key = get_cache_key(text)
	return cache.get(key)

def set_cached_result(text: str, result: dict):
	"""Store result in cache"""
	if len(cache) >= CACHE_MAX_SIZE:
		# Simple eviction: remove oldest 10%
		keys_to_remove = list(cache.keys())[:CACHE_MAX_SIZE // 10]
		for k in keys_to_remove:
			del cache[k]
	cache[get_cache_key(text)] = result


@app.before_request
def start_timer():
	"""Record request start time"""
	g.start_time = time.time()

@app.after_request
def log_requeset(response):
	"""Log request duration"""
	if hasattr(g, 'start_time'):
		duration = (time.time() - g.start_time) * 1000
		logger.info(f"{request.method} {request.path} - {response.status_code} - {duration:.1f}ms")
	return response

@app.route('/health', methods=['GET'])
def health_check():
	return jsonify({
		'status': 'healthy',
		'cache_size': len(cache),
		'cache_max': CACHE_MAX_SIZE
	})

@app.route('/analyze', methods=['POST'])
def analyze_sentiment():
	try:
		data = request.get_json()

		if not data:
			return jsonify({'error': 'No JSON data provided'}), 400
		
		text = data.get('text', '').strip()

		if not text:
			return jsonify({'error': 'No text provided'}), 400

		if len(text) > 5000:
			return jsonify({'error': 'Text too long'}), 400

		# Check cache first
		cached = get_cached_result(text)
		if cached:
			return jsonify({**cached, 'cached': True})

		# Run inference
		start = time.time()
		result = classifier(text)[0]
		inference_time = (time.time() - start) * 1000

		response = {
			'label': result['label'],
			'score': round(result['score'], 4),
			'text': text[:100] + '...' if len(text) > 100 else text,
			'inference_ms': round(inference_time, 1),
			'cached': False
		}

		# Cache the result
		set_cached_result(text, {
			'label': response['label'],
			'score': response['score'],
			'text': response['text']
		})

		return jsonify(response)

	except Exception as e:
		logger.error(f"Error: {str(e)}")
		return jsonify({'error': 'Internal server error'}), 500

@app.route('/analyze/batch', methods=['POST'])
def analyze_batch():
	try:
		data = request.get_json()

		if not data or 'texts' not in data:
			return jsonify({'error': 'No texts array provided'}), 400

		texts = data['texts']

		if not isinstance(texts, list) or len(texts) == 0:
			return jsonify({'error': 'texts must be a non_empty array'}), 400

		if len(texts) > 100:
			return jsonify({'error': 'Too many texts'}), 400
		results = []
		texts_to_process = []
		indices_to_process = []

		# Check cache for each text
		for i, text in enumerate(texts):
			cached = get_cached_result(text)
			if cached:
				results.append({**cached, 'cached': True})
			else:
				results.append(None)
				texts_to_process.append(text)
				indices_to_process.append(i)

		# Batch process uncached texts
		if texts_to_process:
			start = time.time()
			batch_results = classifier(texts_to_process)
			inference_time = (time.time() - start) * 1000

			for idx, (br, text) in zip(indices_to_process, zip(batch_results, texts_to_process)):
				result = {
					'label': br['label'],
					'score': round(br['score'], 4),
					'text': text[:50] + '...' if len(text) > 50 else text,
					'cached': False
				}

				results[idx] = result
				set_cached_result(text, result)

		cache_hits = sum(1 for r in results if r.get('cached'))

		return jsonify({
			'results': results,
			'count': len(results),
			'cache_hits': cache_hits,
			'processed': len(texts_to_process)
		})

	except Exception as e:
		logger.error(f"Error: {str(e)}")
		return jsonify({'error': 'Internal server error'}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
	"""Return API statistics"""
	return jsonify({
		'cache_size': len(cache),
		'cache_max_size': CACHE_MAX_SIZE,
		'cache_utilization': f"{len(cache)/CACHE_MAX_SIZE*100:.1f}%"
	})

@app.route('/')
def home():
	return render_template('index.html')

if __name__ == '__main__':
	app.run(host='0.0.0.0', port=5000, debug=True)
