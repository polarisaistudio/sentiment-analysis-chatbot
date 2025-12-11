#model.py - Load and test the sentiment analysis model

from transformers import pipeline
import time

print("Loading model... (this may take 30-60 seconds first time)")
start = time.time()

#The pipeline automatically downloads and caches the model
#Default model: distilbert-base-uncased-finetuned-sst-2-english
classifier = pipeline('sentiment-analysis')

print(f"Model loaded in {time.time() - start:.1f} seconds")

#Test with sample texts
test_texts = [
	"I absolutely love this product! Best purchase ever!",
	"This is terrible. Complete waste of money.",
	"It's okay, nothing sepcial but gets the job done.",
	"The customer service was incredibly helpful and friendly!",
	"Shipping took forever and the item arrived damaged."
]

print("\n" + "="*50)
print("SENTIMENT ANLAYSIS RESULTS")
print("="*50)

for text in test_texts:
	result = classifier(text)[0]
	emoji = "✅" if result['label'] == 'POSITIVE' else "❌"
	print(f"\n{emoji} {result['label']} ({result['score']:.1%})")
	print(f"   \"{text[:50]}...\"" if len(text) > 50 else f"   \"{text}\"")
