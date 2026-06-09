# RAG Fundamentals

Repositório técnico dedicado à implementação e demonstração de arquiteturas de **Retrieval-Augmented Generation (RAG)**. O projeto explora desde o fluxo básico de indexação até técnicas avançadas de otimização de busca e avaliação métrica de resultados.

O objetivo principal é fornecer uma base sólida para o desenvolvimento de sistemas de busca semântica e geração de texto contextualizada, com foco em dados estruturados (financeiros) e não estruturados.

## Funcionalidades e Componentes

O projeto é estruturado de forma modular, permitindo a análise individual de cada componente crítico de um pipeline RAG moderno.

### 1. Ingestão e Processamento de Dados
Módulos responsáveis pela preparação do conhecimento que será consultado pelo LLM.
*   **Processamento de Texto**: Estratégias de *Recursive Chunking* e gerenciamento de metadados para otimizar a granularidade da recuperação (`rag_embedding_chunks.py`).
*   **Dados Tabulares**: Fluxo de serialização de DataFrames (Pandas) para contexto de linguagem natural, permitindo consultas complexas sobre planilhas e extratos (`rag_tabulares.py`).
*   **Indexação Vetorial**: Integração nativa com **ChromaDB** para armazenamento persistente e busca por similaridade.

### 2. Recuperação Avançada (Reranking)
Implementação de técnicas para mitigar o ruído inerente à busca vetorial pura.
*   **Cross-Encoders**: Uso de modelos de re-classificação (`rag_cross_encoder.py`) para validar a relevância semântica dos documentos recuperados antes da fase de geração, aumentando a precisão da resposta final.

### 3. Framework de Avaliação (Ragas)
Implementações para aferição qualitativa do sistema utilizando a metodologia RAGAS.
*   **Métricas de Desempenho**: Avaliação de *Faithfulness*, *Answer Relevancy* e *Context Precision*.
*   **Ambientes de Execução**: Suporte para avaliação via **Google Gemini API** (`rag_assessment.py`) e implementações 100% locais via **Ollama/Llama3** (`rag_assessment_local.py`), garantindo flexibilidade e privacidade.

## Stack Tecnológica

*   **LLMs/GenAI**: Google Gemini Pro, Ollama (Llama 3).
*   **Vector Database**: ChromaDB.
*   **Embeddings**: SentenceTransformers (MiniLM), Google Generative AI Embeddings.
*   **Orquestração e Dados**: LangChain, Pandas.
*   **Reranker**: MS-MARCO Cross-Encoder.
*   **Avaliação**: Ragas Framework.

## Estrutura do Repositório

*   `rag_first.py`: Implementação de referência (Baseline) do pipeline RAG.
*   `rag_embedding_chunks.py`: Demonstração de chunking e metadados.
*   `rag_tabulares.py`: Engine de processamento de dados estruturados.
*   `rag_cross_encoder.py`: Camada de reranking para alta precisão.
*   `rag_assessment.py`: Pipeline de avaliação em nuvem.
*   `rag_assessment_local.py`: Pipeline de avaliação local (Ollama).

Este repositório serve como uma fundação técnica para engenheiros de IA que buscam implementar sistemas RAG robustos, escaláveis e verificáveis.
