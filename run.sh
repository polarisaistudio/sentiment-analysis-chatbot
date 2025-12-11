# Build the image
docker build -t sentiment-chatbot .

# Run the container
docker run -p 5000:5000 sentiment-chatbot

# Test it
curl http://localhost:5000/health
