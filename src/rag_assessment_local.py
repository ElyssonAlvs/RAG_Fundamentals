import os
from dotenv import load_dotenv
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

load_dotenv()

llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model="gemini-2.0-flash"))
embeddings = LangchainEmbeddingsWrapper(
    GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
)

samples = [
    SingleTurnSample(
        user_input="Quanto gastei com academia?",
        response="Você gastou R$150,00 com Academia Mensalidade em outubro de 2023.",
        retrieved_contexts=[
            "Gasto de R$150.0 em 2023-10-09 para Academia Mensalidade na categoria Saúde.",
            "Gasto de R$350.75 em 2023-10-04 para Supermercado Extra na categoria Alimentação."
        ],
        reference="R$150,00 na categoria Saúde."
    ),
    SingleTurnSample(
        user_input="Qual foi meu gasto com transporte?",
        response="Você gastou R$25,00 com Uber para o trabalho em outubro.",
        retrieved_contexts=[
            "Gasto de R$25.0 em 2023-10-07 para Uber para o trabalho na categoria Transporte."
        ],
        reference="R$25,00 com Uber para o trabalho."
    ),
    SingleTurnSample(
        user_input="Quanto gastei com alimentação?",
        response="Você teve gastos com alimentação no Supermercado Extra por R$350,75.",
        retrieved_contexts=[
            "Gasto de R$350.75 em 2023-10-04 para Supermercado Extra na categoria Alimentação.",
            "Gasto de R$150.0 em 2023-10-09 para Academia Mensalidade na categoria Saúde."
        ],
        reference="R$350,75 no Supermercado Extra."
    ),
]

dataset = EvaluationDataset(samples=samples)

resultado = evaluate(
    dataset=dataset,
    metrics=[
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]
)

print("\n=== Scores gerais ===")
print(resultado)

print("\n=== Por pergunta ===")
df = resultado.to_pandas()
print(df[["user_input", "faithfulness", "answer_relevancy", "context_precision", "context_recall"]].to_string())