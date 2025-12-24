from fastapi import APIRouter
from services.executarService import diagnosticoIA
from evaluation.relatorio_consulta import gerar_relatorio_consulta


router = APIRouter()

service = diagnosticoIA(caminhoModelo="model")


@router.get("/diagnostico")
def diagnostico_novo(sintomas: str):
    sintomas_list = [s.strip() for s in sintomas.split(",") if s.strip()]

    top3, confianca, palavras = service.predict_top3_explicavel(sintomas_list)

    return {
        "sintomas": sintomas_list,
        "top_3_diagnosticos": top3,
        "grafico": "/static/reports/consulta.png",
        "nivel_confianca": confianca,
        "palavras_relevantes": palavras,
        "observacao": (
            "Esta ferramenta apresenta associações estatísticas entre sintomas e doenças. "
            "A interpretação clínica deve ser realizada exclusivamente por um profissional de saúde."
        )
    }

