import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    top_k_accuracy_score
)

from services.dataService import dataset_completo
from sklearn.model_selection import train_test_split


# ----------------------------
# Caminhos
# ----------------------------
MODEL_DIR = "model"
OUTPUT_DIR = "evaluation/resultados"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# Carregar artefatos
# ----------------------------
modelo = joblib.load(os.path.join(MODEL_DIR, "modelo_HealthIA.pkl"))
vetorizador = joblib.load(os.path.join(MODEL_DIR, "vetorizador_HealthIA.pkl"))
encoder = joblib.load(os.path.join(MODEL_DIR, "encoderY_HealthIA.pkl"))

# ----------------------------
# Dados
# ----------------------------
df = dataset_completo()

X = df["sintomas"].astype(str)
y = df["diagnostico"].astype(str)
y_encoded = encoder.transform(y)

# Split (controle científico)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.25,
    random_state=42,
    stratify=y_encoded
)

# Vetorização
X_test_vec = vetorizador.transform(X_test)

# ----------------------------
# Predições
# ----------------------------
y_proba = modelo.predict_proba(X_test_vec)
y_pred = np.argmax(y_proba, axis=1)

# ----------------------------
# Métricas
# ----------------------------
acc_top1 = accuracy_score(y_test, y_pred)
acc_top3 = top_k_accuracy_score(y_test, y_proba, k=3)

report = classification_report(
    y_test,
    y_pred,
    target_names=encoder.classes_,
    digits=3
)

# ----------------------------
# Salvar relatório
# ----------------------------
with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write("=== MÉTRICAS DO MODELO HEALTHIA ===\n\n")
    f.write(f"Accuracy Top-1: {acc_top1:.3f}\n")
    f.write(f"Accuracy Top-3: {acc_top3:.3f}\n\n")
    f.write(report)

print("✔ Relatório salvo")

# ----------------------------
# Matriz de Confusão
# ----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_,
    annot=False,
    cmap="Blues"
)

plt.title("Matriz de Confusão  HealthIA")
plt.xlabel("Predito")
plt.ylabel("Real")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("static/reports/confusion_matrix.png", bbox_inches="tight")
plt.close()

plt.savefig("static/reports/heatmap.png", bbox_inches="tight")
plt.close()


print("✔ Matriz de confusão salva")
