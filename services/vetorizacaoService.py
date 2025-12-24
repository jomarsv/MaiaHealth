from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction import text
from services.dataService import dataset_completo
import re

# Stopwords clínicas
STOPWORDS_PT = list(text.ENGLISH_STOP_WORDS.union({
    "de", "do", "da", "dos", "das",
    "e", "ou", "em", "no", "na", "nas", "nos",
    "para", "por", "com", "sem",
    "ao", "aos", "à", "às",
    "que", "como", "mais", "menos"
}))


def normalizar_texto(texto: str) -> str:
    texto = texto.lower()
    texto = re.sub(r"[^a-zà-ÿ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def vetorizador():
    df = dataset_completo()
    X = df["sintomas"].astype(str).apply(normalizar_texto)

    tfidf = TfidfVectorizer(
        stop_words=STOPWORDS_PT,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.85,
        token_pattern=r"(?u)\b[a-zà-ÿ]{3,}\b"
    )

    tfidf.fit(X)
    return tfidf


def encode_Y():
    label_encoder = LabelEncoder()
    df = dataset_completo()
    y = df["diagnostico"].astype(str)
    return label_encoder.fit_transform(y)

