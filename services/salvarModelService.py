import os
import joblib


def salvar_encoderY(label_encoder):
    os.makedirs("model", exist_ok=True)
    joblib.dump(label_encoder, "model/encoderY_HealthIA.pkl")
    print("✔ Encoder Y salvo com sucesso")


def salvar_vetorizador(vetorizador):
    os.makedirs("model", exist_ok=True)
    joblib.dump(vetorizador, "model/vetorizador_HealthIA.pkl")
    print("✔ Vetorizador salvo com sucesso")


def salvar_modelo(modelo):
    os.makedirs("model", exist_ok=True)
    joblib.dump(modelo, "model/modelo_HealthIA.pkl")
    print("✔ Modelo salvo com sucesso")
