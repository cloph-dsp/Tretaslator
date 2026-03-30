# Tretaslator

> A Portuguese excuse detector that calls out your BS in brutal honesty.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Transformers](https://img.shields.io/badge/Transformers-4.30+-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## What is This?

A final project for an advanced Python course. I built an NLU classifier using DistilBERT to detect and translate Portuguese excuses into painfully honest translations. Because apparently, we needed a machine to roast us.

## Features

- Classifies Portuguese excuses into 11 brutal categories
- Translates them into honest, soul-crushing language
- BERT-based deep learning (overkill, but it works)
- Simple Flask web interface

## The 11 Ways You Make Excuses

| Category | Translation |
|----------|-------------|
| Fuga_Social | "I'm ghosting this" |
| Falso_Fitness | "My gym card has dust" |
| Ego_Corporativo | "I just wanna hear myself talk" |
| Armadilha_Mortal | "This will blow up" |
| Bancarrota_Emocional | "Retail therapy incoming" |
| Inercia_Generica_Sem_Esforco | "Too lazy" |
| Ocupado_Cronico | "Always busy, never productive" |
| Desculpa_Tecnica | "Blame the computer" |
| Esquecimento_Conveniente | "Selective amnesia" |
| Justificacao_Posteriori | "Fake it till you make it" |
| Atraso_Garantido | "I'm still in bed" |

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/Tretaslator.git
cd Tretaslator
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open [http://localhost:5000](http://localhost:5000)

## Why DistilBERT?

Accuracy: 80.10% | It gets the job done.

## License

MIT - use it however you want.
