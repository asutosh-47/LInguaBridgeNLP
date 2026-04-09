import nltk
import spacy
import speech_recognition as sr
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.wsd import lesk
from nltk import CFG, ChartParser
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('averaged_perceptron_tagger', quiet=True)

nlp = spacy.load("en_core_web_md")

class MasterLinguaBridge:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.recognizer = sr.Recognizer()
        self.vectorizer = TfidfVectorizer()

        self.grammar = CFG.fromstring("""
            S -> Pronoun VP | Noun VP
            VP -> V NP | V PP | V NP PP
            NP -> Det N | N | NP PP | Adj N
            PP -> P NP
            Det -> 'the' | 'a' | 'his'
            N -> 'money' | 'bank' | 'river' | 'john' | 'account'
            Adj -> 'financial' | 'muddy'
            V -> 'deposit' | 'reach' | 'opened'
            P -> 'in' | 'of'
            Pronoun -> 'i' | 'he'
        """)
        self.parser = ChartParser(self.grammar)

        self.translation_rules = {
            'bank_financial': 'banco',
            'bank_river': 'orilla',
            'deposit': 'deposito',
            'reach': 'llego',
            'money': 'dinero',
            'the': 'el/la',
            'in': 'en',
            'of': 'de',
            'river': 'río',
            'i': 'yo',
            'he': 'él',
            'john': 'John'
        }

    def capture_voice(self):
        with sr.Microphone() as source:
            print("Listening... Speak a sentence:")
            self.recognizer.adjust_for_ambient_noise(source)
            audio = self.recognizer.listen(source)
        try:
            return self.recognizer.recognize_google(audio)
        except:
            return None

    def unit1_lexical(self, text):
        doc = nlp(text)
        entities = [(ent.text, ent.label_) for ent in doc.ents]
        pos_tags = [(token.text, token.pos_) for token in doc]
        try:
            tfidf = self.vectorizer.fit_transform([text]).todense()
            keywords = self.vectorizer.get_feature_names_out()
        except ValueError:
            keywords = []
        return entities, pos_tags, keywords

    def unit2_syntax(self, tokens, text):
        doc = nlp(text)
        dependencies = [(token.text, token.dep_, token.head.text) for token in doc]
        try:
            trees = list(self.parser.parse(tokens))
            cfg_valid = len(trees) > 0
        except ValueError:
            cfg_valid = False
        return dependencies, cfg_valid

    def unit3_semantics(self, text, tokens, lemmas):
        doc = nlp(text)
        embeddings = doc.vector
        senses = [lesk(tokens, lemma, pos='n') for lemma in lemmas]
        definitions = [s.definition() if s else "" for s in senses]
        return embeddings, definitions

    def process_full_pipeline(self):
        text = self.capture_voice()
        if not text:
            return "Voice capture failed."

        text_lower = text.lower()
        tokens = word_tokenize(text_lower)
        lemmas = [self.lemmatizer.lemmatize(t) for t in tokens]

        entities, pos, keywords = self.unit1_lexical(text)
        deps, cfg_valid = self.unit2_syntax(tokens, text)
        embeddings, definitions = self.unit3_semantics(text, tokens, lemmas)

        translated = []
        for word, lemma, definition in zip(tokens, lemmas, definitions):
            if lemma == 'bank':
                if 'financial' in definition or 'money' in definition or 'deposit' in definition:
                    translated.append(self.translation_rules['bank_financial'])
                else:
                    translated.append(self.translation_rules['bank_river'])
            else:
                translated.append(self.translation_rules.get(lemma, lemma))

        final_translation = " ".join(translated)

        return {
            "Original_Input": text,
            "Unit1_NER": entities,
            "Unit1_TFIDF_Keywords": list(keywords),
            "Unit2_CFG_Valid": cfg_valid,
            "Unit3_Disambiguation": definitions,
            "Final_Translation": final_translation
        }

if __name__ == "__main__":
    app = MasterLinguaBridge()
    result = app.process_full_pipeline()
    
    for key, value in result.items():
        print(f"{key}: {value}")