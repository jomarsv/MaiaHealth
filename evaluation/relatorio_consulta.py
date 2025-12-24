import matplotlib
matplotlib.use("Agg")

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from services.vetorizacaoService import vetorizador, normalizar_texto

MODELO_PATH = "model/modelo_HealthIA.pkl"

def gerar_relatorio_consulta(sintomas: str):

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pasta = os.path.join(BASE_DIR, "static", "reports")
    os.makedirs(pasta, exist_ok=True)

    caminho_grafico = os.path.join(pasta, "consulta.png")

    modelo = joblib.load(MODELO_PATH)
    tfidf = vetorizador()

    sintomas_norm = normalizar_texto(sintomas)
    X = tfidf.transform([sintomas_norm])

    probs = modelo.predict_proba(X)[0]
    idx = int(np.argmax(probs))

    diagnostico = modelo.classes_[idx]
    probabilidade = float(probs[idx])

    # ===== GRÁFICO =====
    plt.figure(figsize=(6, 4))
    plt.bar(["Diagnóstico"], [probabilidade * 100], color="#1976d2")
    plt.xticks([0], [diagnostico], rotation=15)
    plt.ylabel("Probabilidade (%)")
    plt.title("Resultado da Consulta")
    plt.ylim(0, 100)

    plt.text(
        0,
        probabilidade * 100 + 2,
        f"{probabilidade * 100:.1f}%",
        ha="center",
        fontsize=12,
        fontweight="bold"
    )

    plt.tight_layout()
    plt.savefig(caminho_grafico, dpi=120)
    plt.close()

    return diagnostico, probabilidade
