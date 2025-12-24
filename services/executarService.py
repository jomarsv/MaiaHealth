import os
import joblib
import numpy as np


class diagnosticoIA:

    # -------------------------
    # Stopwords básicas PT-BR
    # -------------------------
    STOPWORDS = {
        "de", "do", "da", "das", "dos",
        "e", "em", "no", "na", "nos", "nas",
        "com", "sem", "por", "para",
        "a", "o", "as", "os"
    }

    def __init__(self, caminhoModelo="model"):
        caminho_modelo = os.path.join(caminhoModelo, "modelo_HealthIA.pkl")
        caminho_vetorizador = os.path.join(caminhoModelo, "vetorizador_HealthIA.pkl")
        caminho_encoder = os.path.join(caminhoModelo, "encoderY_HealthIA.pkl")

        if not os.path.exists(caminho_modelo):
            raise FileNotFoundError(f"Modelo não encontrado em {caminho_modelo}")

        if not os.path.exists(caminho_vetorizador):
            raise FileNotFoundError(f"Vetorizador não encontrado em {caminho_vetorizador}")

        if not os.path.exists(caminho_encoder):
            raise FileNotFoundError(f"Encoder Y não encontrado em {caminho_encoder}")

        self.modelo = joblib.load(caminho_modelo)
        self.vetorizador = joblib.load(caminho_vetorizador)
        self.encoderY = joblib.load(caminho_encoder)

    # -------------------------
    # Normalização
    # -------------------------
    def normalizar_sintomas(self, sintomas: list[str]) -> str:
        texto = " ".join(s.strip().lower() for s in sintomas)
        palavras = texto.split()
        palavras = [p for p in palavras if p not in self.STOPWORDS]
        return " ".join(palavras)

    # -------------------------
    # Extração de ngrams (limpa)
    # -------------------------
    def extrair_ngrams(self, texto: str) -> set[str]:
        palavras = [p for p in texto.split() if p not in self.STOPWORDS]
        ngrams = set(palavras)

        for i in range(len(palavras) - 1):
            bigrama = f"{palavras[i]} {palavras[i+1]}"
            ngrams.add(bigrama)

        return ngrams

    # -------------------------
    # Avaliação do vocabulário
    # -------------------------
    def avaliar_vocabulario(self, texto: str) -> dict:
        vocab = self.vetorizador.vocabulary_
        ngrams = self.extrair_ngrams(texto)

        reconhecidos = [t for t in ngrams if t in vocab]
        desconhecidos = [t for t in ngrams if t not in vocab]

        taxa = len(reconhecidos) / max(len(ngrams), 1)

        return {
            "taxa": taxa,
            "reconhecidos": reconhecidos,
            "desconhecidos": desconhecidos
        }

    # -------------------------
    # Nível de confiança
    # -------------------------
    def classificar_confianca(self, taxa: float) -> str:
        if taxa >= 0.7:
            return "alta"
        elif taxa >= 0.4:
            return "baixa"
        else:
            return "insuficiente"

    # -------------------------
    # Predição principal
    # -------------------------
    def predict_top3(self, sintomas_list: list[str]):
        texto = self.normalizar_sintomas(sintomas_list)

        avaliacao = self.avaliar_vocabulario(texto)
        nivel = self.classificar_confianca(avaliacao["taxa"])

        if nivel == "insuficiente":
            return {
                "sintomas": sintomas_list,
                "nivel_confianca": nivel,
                "mensagem": "Sintomas insuficientes ou fora da base do modelo.",
                "sintomas_reconhecidos": avaliacao["reconhecidos"],
                "sintomas_desconhecidos": avaliacao["desconhecidos"]
            }

        X = self.vetorizador.transform([texto])
        probs = self.modelo.predict_proba(X)[0]

        top3_idx = np.argsort(probs)[-3:][::-1]

        top3 = [
            {
                "doenca": self.encoderY.inverse_transform([i])[0],
                "probabilidade": round(float(probs[i]), 2)
            }
            for i in top3_idx
        ]

        return {
            "sintomas": sintomas_list,
            "nivel_confianca": nivel,
            "top_3_diagnosticos": top3,
            "palavras_relevantes": avaliacao["reconhecidos"]
        }

    # -------------------------
    # Versão explicável (API)
    # -------------------------
    def predict_top3_explicavel(self, sintomas_list: list[str]):
        resultado = self.predict_top3(sintomas_list)

        if resultado.get("nivel_confianca") == "insuficiente":
            return [], resultado["nivel_confianca"], resultado.get("sintomas_reconhecidos", [])

        return (
            resultado["top_3_diagnosticos"],
            resultado["nivel_confianca"],
            resultado["palavras_relevantes"]
        )
