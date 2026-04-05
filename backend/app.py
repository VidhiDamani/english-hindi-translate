from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np, pickle, json, os, re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# ---- Load model files ----
BASE = os.path.join(os.path.dirname(__file__), '..', 'model')

print("Loading models... please wait")
encoder_model = load_model(os.path.join(BASE, 'encoder_model.keras'))
decoder_model = load_model(os.path.join(BASE, 'decoder_model.keras'))
print("Models loaded!")

with open(os.path.join(BASE, 'eng_tokenizer.pkl'), 'rb') as f:
    eng_tok = pickle.load(f)
with open(os.path.join(BASE, 'hin_tokenizer.pkl'), 'rb') as f:
    hin_tok = pickle.load(f)
with open(os.path.join(BASE, 'config.json')) as f:
    cfg = json.load(f)

print("Config keys found:", list(cfg.keys()))

# ---- Use whatever keys exist in config.json ----
max_eng = cfg.get('max_eng_len') or cfg.get('max_eng')
max_hin = cfg.get('max_hin_len') or cfg.get('max_hin')
latent  = cfg.get('latent_dim', 256)

print(f"max_eng={max_eng}, max_hin={max_hin}, latent={latent}")

# ---- Tokenizer helpers ----
start_tok = hin_tok.word_index.get('<start>', 1)
end_tok   = hin_tok.word_index.get('<end>',   2)
idx2word  = {v: k for k, v in hin_tok.word_index.items()}

def clean_english(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s\!\?\.\,\'\-]", '', text)
    return re.sub(r'\s+', ' ', text).strip()

def translate(sentence):
    sentence = clean_english(sentence)
    seq = eng_tok.texts_to_sequences([sentence])
    seq = pad_sequences(seq, maxlen=max_eng, padding='post', truncating='post')

    states = encoder_model.predict(seq, verbose=0)
    target = np.array([[start_tok]])
    result = []

    for _ in range(max_hin):
        out, h, c = decoder_model.predict([target] + states, verbose=0)
        idx  = np.argmax(out[0, -1, :])
        word = idx2word.get(idx, '')

        if idx == end_tok or word in ('', '<end>', '<OOV>'):
            break

        result.append(word)
        target = np.array([[idx]])
        states = [h, c]

    return ' '.join(result) if result else '[could not translate]'

# ---- Routes ----
@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route('/translate', methods=['POST'])
def translate_api():
    data = request.json
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    result = translate(text)
    print(f"  {text} → {result}")
    return jsonify({'translation': result})

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)