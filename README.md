# English ↔ Hindi Neural Machine Translator

A sequence-to-sequence neural machine translation system using LSTM Encoder-Decoder architecture.

## Live Demo
🌐 https://hindi-translator-vidhidamani.azurewebsites.net

## Project Structure
english-hindi-translator/
├── model/           # Saved encoder/decoder models + tokenizers
├── backend/         # Flask REST API
├── frontend/        # Google Translate style UI
├── notebooks/       # Colab training notebook
├── Dockerfile       # Container configuration
└── requirements.txt
## Architecture
- **Encoder**: 2-layer LSTM (512 units) reads English input
- **Context Vector**: Final hidden + cell states passed to decoder  
- **Decoder**: LSTM generates Hindi tokens one by one
- **Training**: 15,000 sentence pairs, EarlyStopping, ReduceLROnPlateau

## NLP Pipeline
1. Unicode normalization (Devanagari)
2. Lowercasing + regex cleaning
3. Length filtering (2-15 words)
4. Keras tokenization (15k vocab each)
5. Sequence padding (95th percentile length)

## Tech Stack
- TensorFlow / Keras
- Flask + Flask-CORS
- Docker
- Azure App Service
- Google Colab (training)

## How to Run Locally
```bash
git clone https://github.com/VidhiDamani/english-hindi-translate.git
cd english-hindi-translate
pip install -r requirements.txt
python backend/app.py
# Open http://localhost:5000
```

## Docker
```bash
docker build -t hindi-translator .
docker run -p 5000:5000 hindi-translator
```

## Results
| Metric | Score |
|--------|-------|
| BLEU-1 | 0.0388|
| BLEU-2 | 0.0167|
| BLEU-4 | 0.0072|
| Best Val Loss | 4.87 |
| BLEU-2 | 0.XX |
| BLEU-4 | 0.XX |
| Best Val Loss | 4.87 |
