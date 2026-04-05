from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np, pickle, json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# Load everything once at startup
BASE = os.path.join(os.path.dirname(__file__), '..', 'model')
encoder_model = load_model(os.path.join(BASE, 'encoder_model.keras'))
decoder_model = load_model(os.path.join(BASE, 'decoder_model.keras'))
with open(os.path.join(BASE, 'eng_tokenizer.pkl'), 'rb') as f:
    eng_tok = pickle.load(f)
with open(os.path.join(BASE, 'hin_tokenizer.pkl'), 'rb') as f:
    hin_tok = pickle.load(f)
with open(os.path.join(BASE, 'config.json')) as f:
    cfg = json.load(f)

max_eng   = cfg['max_eng']
max_hin   = cfg['max_hin']
latent    = cfg['latent_dim']
start_tok = hin_tok.word_index['<start>']
end_tok   = hin_tok.word_index['<end>']
idx2word  = {v: k for k, v in hin_tok.word_index.items()}

def translate(sentence):
    seq = eng_tok.texts_to_sequences([sentence])
    seq = pad_sequences(seq, maxlen=max_eng, padding='post')
    states = encoder_model.predict(seq, verbose=0)
    target = np.zeros((1, 1))
    target[0, 0] = start_tok
    result = []
    for _ in range(max_hin):
        out, h, c = decoder_model.predict([target] + states, verbose=0)
        idx = np.argmax(out[0, -1, :])
        word = idx2word.get(idx, '')
        if word in ('<end>', '') or not word:
            break
        result.append(word)
        target[0, 0] = idx
        states = [h, c]
    return ' '.join(result) or '...'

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
    return jsonify({'translation': result})

if __name__ == '__main__':
    app.run(debug=True, port=5000)