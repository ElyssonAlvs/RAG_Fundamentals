import chromadb
from sentence_transformers import CrossEncoder, SentenceTransformer

# Cross-encoder roda local, sem API key
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

pergunta = "Qual foi meu maior gasto em maio?"

# Chunks candidatos (viriam da busca vetorial)
candidatos = [
    "Em 2025-05-01, gasto de R$45.00 na categoria Alimentação: Almoço restaurante.",
    "Em 2025-05-03, gasto de R$89.90 na categoria Alimentação: Supermercado mensal.",
    "Em 2025-05-05, gasto de R$35.00 na categoria Lazer: Cinema com amigos.",
    "Em 2025-05-10, gasto de R$120.00 na categoria Saúde: Consulta médica.",
    "Em 2025-05-02, gasto de R$12.50 na categoria Transporte: Uber para o trabalho.",
]

# Reranker avalia cada par (pergunta, chunk)
pares = [(pergunta, chunk) for chunk in candidatos]
scores = reranker.predict(pares)

# Ordena por score decrescente
ranked = sorted(zip(scores, candidatos), reverse=True)

print("Resultado após reranking:\n")
for score, chunk in ranked:
    print(f"  Score: {score:.3f} | {chunk[:80]}...")
