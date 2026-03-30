"""
Tretaslator - Portuguese Text Classification App
Uses DistilBERT for intent detection of Portuguese excuses
"""

from flask import Flask, render_template, request, jsonify
import torch
import os
import json

app = Flask(__name__)
messages = []

# Model settings
MODEL_PATH = 'bert_model'
MAX_LENGTH = 128

# Intent responses
intent_responses = {
    "Fuga_Social": "Cafe adiado ate ao fim dos tempos.",
    "Falso_Fitness": "Plano fitness cancelado por motivos de forca maior.",
    "Ego_Corporativo": "Reuniao marcada para alguem que quer muito ouvir a propria voz e justificar salario.",
    "Armadilha_Mortal": "Conflito garantido. O caos entrou no grupo.",
    "Bancarrota_Emocional": "Compra impulsiva para tapar vazio existencial. A carteira que sobreviva.",
    "Inercia_Generica_Sem_Esforco": "Desculpa tao mole que nem se mantem em pe.",
    "Ocupado_Cronico": "Ta ocupado que precisa de agenda para abrir a agenda.",
    "Desculpa_Tecnica": "A atirar culpas para um cabo USB.",
    "Esquecimento_Conveniente": "A memoria foi fazer horas extra noutro sitio.",
    "Justificacao_Posteriori": "Claro que era esse o plano...",
    "Atraso_Garantido": "Chegada atrasada prevista. Ainda nem saiu de casa."
}

# Load BERT model
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# Load label mapping
with open(f'{MODEL_PATH}/label_mapping.json', 'r', encoding='utf-8') as f:
    label_mapping = json.load(f)
idx_to_label = {int(k): v for k, v in label_mapping.items()}

def predict_intent(text):
    """Predict intent using BERT model"""
    encoding = tokenizer(
        text,
        add_special_tokens=True,
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    with torch.no_grad():
        outputs = model(**encoding)
        pred = torch.argmax(outputs.logits, dim=1).item()
    
    return idx_to_label[pred]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/send', methods=['POST'])
def send():
    msg_text = request.json.get('message')
    if msg_text:
        new_msg = {"sender": "Mensagem", "text": msg_text}
        messages.append(new_msg)
        
        # Predict intent using BERT
        predicted_intent = predict_intent(msg_text)
        response_text = intent_responses.get(predicted_intent, "Nao consegui identificar a intencao. Tenta outra mentira!")
        bot_response = {"sender": "Traducao", "text": f"{response_text}"}
        messages.append(bot_response)
    return jsonify({"status": "ok"})

@app.route('/get_messages')
def get_messages():
    return jsonify(messages)

if __name__ == '__main__':
    print("Starting Tretaslator with BERT model...")
    print("Model: distilbert-base-multilingual-cased (134M parameters)")
    app.run(port=5000, debug=True)
