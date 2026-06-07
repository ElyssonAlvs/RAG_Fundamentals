import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb

# Simula sua planilha de gastos
dados = [
    {"data": "2025-05-01", "categoria": "Alimentação",
        "valor": 45.00, "descricao": "Almoço restaurante"},
    {"data": "2025-05-02", "categoria": "Transporte",
        "valor": 12.50, "descricao": "Uber para o trabalho"},
    {"data": "2025-05-03", "categoria": "Alimentação",
        "valor": 89.90, "descricao": "Supermercado mensal"},
    {"data": "2025-05-05", "categoria": "Lazer",
        "valor": 35.00, "descricao": "Cinema com amigos"},
    {"data": "2025-05-10", "categoria": "Saúde",
        "valor": 120.00, "descricao": "Consulta médica"},
]

df = pd.DataFrame(dados)

# Serialização: cada linha vira uma frase natural


def serializar_linha(row):
    return (
        f"Em {row['data']}, gasto de R${row['valor']:.2f} "
        f"na categoria {row['categoria']}: {row['descricao']}."
    )


df["texto"] = df.apply(serializar_linha, axis=1)
print("Chunks gerados:")
for t in df["texto"]:
    print(f"  {t}")
