# English ↔ Hindi Neural Machine Translator

A sequence-to-sequence neural machine translation system built using LSTM Encoder-Decoder architecture, trained on 15,000 English-Hindi sentence pairs.

##  Live Demo
https://hindi-translator-vidhidamani.azurewebsites.net

##  Project Structure
english-hindi-translator/
├── model/           → Saved encoder/decoder models + tokenizers
├── backend/         → Flask REST API
├── frontend/        → Google Translate style UI (HTML/CSS/JS)
├── notebooks/       → Google Colab training notebook
├── Dockerfile       → Container configuration
└── requirements.txt → Python dependencies

##  Architecture
- Encoder: 2-layer LSTM reads English input word by word
- Context Vector: Final hidden + cell states transferred to decoder
- Decoder: LSTM generates Hindi tokens one at a time

##  NLP Preprocessing Pipeline
1. Unicode normalization (for Devanagari script)
2. Lowercasing and regex cleaning
3. Length filtering (2–15 words)
4. Keras word-level tokenization (15k vocab)
5. Sequence padding to 95th percentile length

##  Tech Stack
- TensorFlow / Keras — model training
- Flask + Flask-CORS — REST API
- HTML / CSS / JavaScript — frontend
- Docker — containerization
- Azure App Service — cloud deployment
- Google Colab — GPU training

##  Run Locally
git clone https://github.com/VidhiDamani/english-hindi-translate.git
cd english-hindi-translate
pip install -r requirements.txt
python backend/app.py
Open http://localhost:5000

##  Run with Docker
docker build -t hindi-translator .
docker run -p 5000:5000 hindi-translator
Open http://localhost:5000

## 📊 Results
| Metric    |  Score  |
|-----------|---------|
| BLEU-1    | 0.0388  |
| BLEU-2    | 0.0.167 |
| BLEU-4    | 0.0072  |
| Val Loss  |   4.87  |
| Val Acc   |  28.8%  |
