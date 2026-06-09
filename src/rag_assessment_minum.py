import os
import asyncio
from dotenv import load_dotenv
from ragas import evaluate, EvaluationDataset, SingleTurnSample
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import ChatOllama, OllamaEmbeddings

load_dotenv()

llm = LangchainLLMWrapper(
    ChatOllama(model="llama3:8b", temperature=0, timeout=300)
)
embeddings = LangchainEmbeddingsWrapper(
    OllamaEmbeddings(model="llama3:8b")
)

samples = [
    SingleTurnSample(
        user_input="How much did I spend on gym?",
        response="You spent R$150.00 on gym membership in October 2023.",
        retrieved_contexts=[
            "Expense of R$150.0 on 2023-10-09 for Academia Mensalidade in category Saúde.",
        ],
        reference="R$150.00 in category Saúde."
    ),
    SingleTurnSample(
        user_input="What was my transport expense?",
        response="You spent R$25.00 on Uber to work in October.",
        retrieved_contexts=[
            "Expense of R$25.0 on 2023-10-07 for Uber para o trabalho in category Transporte.",
        ],
        reference="R$25.00 on Uber to work."
    ),
]

dataset = EvaluationDataset(samples=samples)

# Apenas duas métricas para reduzir chamadas
resultado = evaluate(
    dataset=dataset,
    metrics=[
        Faithfulness(llm=llm),
        ContextPrecision(llm=llm),
    ]
)

print("\n=== Scores gerais ===")
print(resultado)