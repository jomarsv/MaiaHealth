from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from services.dataService import dataset_completo
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

def acuracia_modelo():
    modelo, vetorizador, encoderY = treinar_modelo()

    df = dataset_completo()
    X = vetorizador.transform(df["sintomas"].astype(str))
    y = encoderY.transform(df["diagnostico"].astype(str))

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    y_pred = modelo.predict(X_test)
    return accuracy_score(y_test, y_pred) * 100


def treinar_modelo():
    print("Buscando dados...")
    df = dataset_completo()

    X_texto = df["sintomas"].astype(str)
    y = df["diagnostico"].astype(str)

    # Encoder
    encoderY = LabelEncoder()
    y_encoded = encoderY.fit_transform(y)

    # Vetorizador
    vetorizador = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95
    )
    X_tfidf = vetorizador.fit_transform(X_texto)

    # Split
    print("Dividindo os dados em treino e teste...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y_encoded, test_size=0.25, random_state=42
    )

    # Modelo
    print("Treinando o modelo...")
    modelo = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        eval_metric="mlogloss",
        random_state=42
    )
    modelo.fit(X_train, y_train)

    return modelo, vetorizador, encoderY
