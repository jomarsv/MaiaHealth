from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from api.sintomas import router as sintomas_router
from evaluation.relatorio_consulta import gerar_relatorio_consulta

app = FastAPI()

# API principal (se já existir, mantém)
app.include_router(sintomas_router, prefix="/sintomas")

# Arquivos estáticos
app.mount("/static", StaticFiles(directory="static"), name="static")

# Página inicial
@app.get("/")
def home():
    return FileResponse("static/index.html")

# 🔥 ENDPOINT DA CONSULTA (ESTE FALTAVA)
@app.get("/consulta")
def consulta(sintomas: str):
    diagnostico, probabilidade = gerar_relatorio_consulta(sintomas)

    return {
        "diagnostico": diagnostico,
        "probabilidade": round(probabilidade * 100, 2),
        "grafico": "/static/reports/consulta.png"
    }
