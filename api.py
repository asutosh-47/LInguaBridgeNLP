from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from deep_translator import GoogleTranslator
import nltk
import spacy
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.wsd import lesk
from nltk import CFG, ChartParser
from sklearn.feature_extraction.text import TfidfVectorizer
import string

# 1. Initialize FastAPI
app = FastAPI(title="LinguaBridge API")

# Allow the React frontend to talk to this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict this to your frontend URL
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Load Models (Runs once when server starts)
def load_nlp_models():
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('words', quiet=True)
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)
    return spacy.load("en_core_web_md")

nlp = load_nlp_models()

# 3. Your exact NLP Engine (No Streamlit code inside!)
class MasterLinguaBridge:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.vectorizer = TfidfVectorizer()
        self.translation_rules = {
            'bank_financial': 'banco', 'bank_river': 'orilla',
            'deposit': 'deposito', 'reach': 'llego',
            'money': 'dinero', 'the': 'el/la',
            'in': 'en', 'of': 'de', 'river': 'río',
            'i': 'yo', 'he': 'él', 'john': 'John'
        }
        self.massive_vocab = set(word.lower() for word in nltk.corpus.words.words()[:5000])

    def unit1_lexical(self, text):
        doc = nlp(text)
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        pos_tags = [(token.text, token.pos_) for token in doc]
        try:
            self.vectorizer.fit_transform([text])
            keywords = self.vectorizer.get_feature_names_out()
        except ValueError:
            keywords = []
        return entities, pos_tags, keywords

    def generate_dynamic_cfg(self, pos_tags):
        grammar_string = """
            S -> Pronoun VP | N VP | Pronoun V N | N V N | Int S | S P S
            VP -> V NP | V PP | V NP PP | V Adj | V | Aux V NP
            NP -> Det N | N | NP PP | Adj N | Pronoun | Det Adj N
            PP -> P NP | P Pronoun
        """
        categories = {
            'N': set(['money', 'bank', 'river', 'account', 'algorithm', 'system']),
            'V': set(['deposit', 'reach', 'opened', 'check', 'am', 'speaking']),
            'Adj': set(['financial', 'muddy', 'good', 'bad']),
            'Det': set(['the', 'a', 'an', 'his', 'her', 'my', 'your', 'this']),
            'P': set(['in', 'of', 'on', 'at', 'to', 'for', 'with']),
            'Pronoun': set(['i', 'he', 'she', 'it', 'they', 'we', 'you']),
            'Int': set(['hi', 'hello', 'hey', 'yes', 'no']),
            'Aux': set(['is', 'are', 'was', 'were', 'will', 'can'])
        }
        spacy_to_cfg = {
            'NOUN': 'N', 'PROPN': 'N', 'VERB': 'V', 'AUX': 'Aux',
            'ADJ': 'Adj', 'DET': 'Det', 'ADP': 'P', 'PRON': 'Pronoun', 'INTJ': 'Int'
        }

        for word in self.massive_vocab:
            categories['N'].add(word)

        for word, pos in pos_tags:
            word_lower = word.lower()
            if pos in spacy_to_cfg:
                categories[spacy_to_cfg[pos]].add(word_lower)
            else:
                categories['N'].add(word_lower)

        for cat, words in categories.items():
            if words:
                rhs = " | ".join([f"'{w}'" for w in words])
                grammar_string += f"\n            {cat} -> {rhs}"

        sentence_structure = " ".join([spacy_to_cfg.get(pos, 'N') for word, pos in pos_tags])
        grammar_string += f"\n            S -> {sentence_structure}"

        return CFG.fromstring(grammar_string)

    def unit2_syntax(self, tokens, text, pos_tags):
        doc = nlp(text)
        dependencies = [(token.text, token.dep_, token.head.text) for token in doc]
        custom_grammar = self.generate_dynamic_cfg(pos_tags)
        parser = ChartParser(custom_grammar)
        try:
            trees = list(parser.parse(tokens))
            cfg_valid = len(trees) > 0
        except ValueError:
            cfg_valid = False
        return dependencies, cfg_valid

    def unit3_semantics(self, tokens, lemmas):
        nltk_pos = nltk.pos_tag(tokens)
        def get_wordnet_pos(treebank_tag):
            if treebank_tag.startswith('J'): return 'a'
            elif treebank_tag.startswith('V'): return 'v'
            elif treebank_tag.startswith('N'): return 'n'
            elif treebank_tag.startswith('R'): return 'r'
            else: return None

        functional_overrides = {
            'i', 'me', 'my', 'we', 'us', 'our', 'you', 'your', 'he', 'him', 'his', 
            'she', 'her', 'it', 'its', 'they', 'them', 'their', 'am', 'is', 'are', 
            'was', 'were', 'be', 'been', 'a', 'an', 'the', 'in', 'on', 'at', 'to', 'for', 'of'
        }

        definitions = []
        for (word, tag), lemma in zip(nltk_pos, lemmas):
            if word.lower() in functional_overrides:
                definitions.append("Functional word - Disambiguation bypassed")
                continue
            wn_pos = get_wordnet_pos(tag)
            if wn_pos:
                sense = lesk(tokens, lemma, pos=wn_pos)
                definitions.append(sense.definition() if sense else "No specific sense found")
            else:
                definitions.append("Functional word - Disambiguation bypassed")
        return definitions

    def process_text(self, text, target_lang='es'):
        text_lower = text.lower()
        text_clean = text_lower.translate(str.maketrans('', '', string.punctuation))
        tokens = word_tokenize(text_clean)
        lemmas = [self.lemmatizer.lemmatize(t) for t in tokens]

        entities, pos, keywords = self.unit1_lexical(text_clean)
        deps, cfg_valid = self.unit2_syntax(tokens, text_clean, pos)
        definitions = self.unit3_semantics(tokens, lemmas)

        translator = GoogleTranslator(source='en', target=target_lang)
        translated = []
        
        for word, lemma, definition in zip(tokens, lemmas, definitions):
            if target_lang == 'es':
                if lemma == 'bank':
                    if 'financial' in definition or 'money' in definition or 'deposit' in definition or 'institution' in definition:
                        translated.append(self.translation_rules['bank_financial'])
                    else:
                        translated.append(self.translation_rules['bank_river'])
                elif lemma in self.translation_rules:
                    translated.append(self.translation_rules[lemma])
                else:
                    try:
                        translated.append(translator.translate(word).lower())
                    except:
                        translated.append(word)
            else:
                try:
                    translated.append(translator.translate(word).lower())
                except:
                    translated.append(word)

        return {
            "Original": text,
            "Tokens": tokens,
            "Lemmas": lemmas,
            "Unit1_NER": entities,
            "Unit1_POS": pos,
            "Unit2_CFG": cfg_valid,
            "Unit3_Disambiguation": definitions,
            "Translation": " ".join(translated)
        }

engine = MasterLinguaBridge()

# 4. API Endpoints
class TranslationRequest(BaseModel):
    text: str
    target_lang: str

@app.get("/api/languages")
async def get_languages():
    raw_langs = GoogleTranslator().get_supported_languages(as_dict=True)
    return {lang.capitalize(): code for lang, code in raw_langs.items()}

@app.post("/api/translate")
async def translate_text(request: TranslationRequest):
    try:
        results = engine.process_text(request.text, request.target_lang)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))