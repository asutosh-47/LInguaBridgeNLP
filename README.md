# LinguaBridge NLP

A comprehensive NLP application built with Streamlit, featuring translation, speech recognition, lemmatization, parsing, and more.

## Features

- Google Translation
- Speech Recognition
- Text Tokenization and Lemmatization
- Word Sense Disambiguation
- Syntactic Parsing
- TF-IDF Vectorization

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/asutosh-47/LInguaBridgeNLP.git
   cd LInguaBridgeNLP
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download spaCy model:
   ```bash
   python -m spacy download en_core_web_md
   ```

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

## Requirements

- Python 3.7+
- Internet connection for translation and speech recognition