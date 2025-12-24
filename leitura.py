from services.treinamentoService import treinar_modelo, acuracia_modelo
from services.salvarModelService import (
    salvar_encoderY,
    salvar_vetorizador,
    salvar_modelo
)


def main():
    print("Buscando dados...")
    
    # Treina o modelo e recebe todos os artefatos
    modelo, vetorizador, encoderY = treinar_modelo()

    # Avalia exatamente o modelo treinado
    acuracia = acuracia_modelo()
    print(f"Acurácia do modelo: {acuracia:.2f}%")

    # Salva os mesmos objetos usados no treino
    salvar_modelo(modelo)
    salvar_vetorizador(vetorizador)
    salvar_encoderY(encoderY)

    print("✔ Pipeline finalizado com sucesso")


if __name__ == "__main__":
    main()
