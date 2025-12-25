# Policy Question Answering System using RAG

A lightweight Retrieval-Augmented Generation (RAG) system that answers company policy questions using only provided documents, with strong hallucination control and prompt engineering.

## Project Overview
This project implements a small Retrieval-Augmented Generation (RAG) system designed to answer questions about company policies such as refunds, shipping, and cancellations.

Instead of relying on the LLM’s internal knowledge, the system retrieves relevant information from policy documents and constrains the model to generate answers strictly from that retrieved context. If the required information is not present, the system explicitly refuses to answer.

The primary goal of this project is to demonstrate:
- Prompt engineering and iteration
- Grounded response generation
- Hallucination avoidance
- Evaluation of LLM outputs

## System Architecture
The system follows a standard Retrieval-Augmented Generation (RAG) pipeline:

1. Policy documents are loaded and cleaned from raw text files
2. Documents are split into overlapping text chunks
3. Each chunk is converted into a vector embedding using a local model
4. Embeddings are stored in a FAISS vector database
5. A user query is embedded and matched against stored vectors
6. Top-k relevant chunks are retrieved
7. Retrieved context is injected into a carefully designed prompt
8. An LLM (via OpenRouter) generates a grounded response
9. If no relevant context exists, the system safely refuses to answer

ASCII overview:
```
Documents → Chunking → Embeddings → FAISS
                                  ↑
User Question → Embedding → Retrieval
                                  ↓
                         Prompt + Context
                                  ↓
                          OpenRouter LLM
                                  ↓
                               Answer
```

## Tech Stack
- Language: Python 3
- Embeddings: sentence-transformers/all-MiniLM-L6-v2 (local, open-source)
- Vector Database: FAISS
- LLM Provider: OpenRouter
- LLM Model: meta-llama/llama-3.3-70b-instruct:free
- Framework Utilities: LangChain (community modules)

## Project Structure
```
rag-policy-assistant/
├── data/
│   └── raw/
│       ├── refund_policy.txt
│       ├── shipping_policy.txt
│       └── cancellation_policy.txt
├── evaluation/
│   └── questions.json          # evaluation set (Step 8)
├── src/
│   ├── rag_pipeline.py         # Steps 4–7 core logic + Step 9 guardrails
│   └── prompts.py              # prompts (IMPROVED_PROMPT used)
├── main.py                     # entry point: builds RAG + runs evaluation
├── requirements.txt
├── README.md
└── .env                        # contains OPENROUTER_API_KEY
```

### Design Choices
- Local embeddings avoid proprietary dependency and keep retrieval fast/deterministic.
- OpenRouter provides flexible model selection with an OpenAI-compatible API surface.
- FAISS is a lightweight, fast vector store ideal for small document collections.

## Data Preparation and Chunking Strategy
The policy documents are provided as plain text files. Each document is loaded and lightly cleaned by normalizing whitespace while preserving semantic structure such as headings and paragraphs.

Documents are split into chunks of 500 characters with a 100-character overlap.

### Rationale
- Smaller chunks improve retrieval precision.
- Overlap prevents loss of meaning at chunk boundaries.
- This balance ensures relevant policy clauses are retrieved without overwhelming the model.

## Prompt Engineering
Prompt quality is critical for controlling hallucinations and ensuring grounded responses. Two prompt versions were used.

### Initial Prompt
```
Use the following context to answer the question.

Context:
{context}

Question:
{question}

Answer:
```
Observed issues:
- The model occasionally inferred information not present in the context.
- Responses lacked explicit refusal behavior for missing information.
- Output structure was inconsistent.

### Improved Prompt (Final)
```
You are a company policy assistant.

Rules:

Answer ONLY using the provided context.

If the answer is not present, respond with:
"The provided documents do not contain this information."

Do NOT use outside knowledge.

Keep responses concise and factual.

Context:
{context}

Question:
{question}

Answer (use bullet points if applicable):
```

### Prompt Improvements
- Explicit grounding instructions restrict the model to retrieved context only.
- A clear refusal response is enforced for missing information.
- Structured output instructions improve readability.
- Lower temperature reduces creative inference.

## Evaluation Methodology
A small evaluation set of five questions was created to test different system behaviors:
- Fully answerable questions
- Partially answerable questions
- Completely unanswerable questions

Evaluation was performed manually using a simple scoring rubric:
- ✅ Correct and grounded
- ⚠️ Partially correct or incomplete
- ❌ Hallucinated or incorrect

## Evaluation Results
| Question Type | Example | Result |
|--------------|--------|--------|
| Answerable | Refund period | ⚠️ |
| Answerable | Refund processing time | ✅ |
| Partial | International shipping | ⚠️ |
| Answerable | Cancellation after shipping | ✅ |
| Unanswerable | CEO name | ✅ |

Insight: The system consistently avoided hallucinations for unanswerable questions by explicitly refusing to answer, which was a primary design goal. During evaluation, the system occasionally prioritized procedural details over eligibility clauses. Increasing top‑k retrieval or adding a reranking step would improve precision. This highlights the importance of retrieval quality in RAG systems.

## Edge Case Handling
FAISS may return low-relevance results even for unrelated queries. To handle this, similarity score thresholds are applied during retrieval. If no chunk meets the relevance threshold, the system responds with:

"The provided documents do not contain this information."

This ensures safe and predictable behavior for out-of-scope queries.

## Trade-offs and Future Improvements
- Evaluation is manual; automated evaluation metrics could be added.
- A reranking step could further improve retrieval accuracy.
- Source citations could be returned alongside answers.
- Support for larger document collections and persistent FAISS index.

## Setup
1. Create and activate a virtual environment (Python 3.11+ recommended).
2. Install dependencies:
   - `pip install -r requirements.txt`
   - If needed: `pip install sentence-transformers langchain-text-splitters langchain-huggingface`
3. Add policy documents to `data/raw`.
4. Create a `.env` file with your key:
   - `OPENROUTER_API_KEY=sk-or-...`

## How to Run
1. Create and activate a virtual environment.
2. Install dependencies:
   - `pip install -r requirements.txt`
   - If needed: `pip install sentence-transformers langchain-text-splitters langchain-huggingface`
3. Add policy documents to `data/raw`.
4. Create `.env` with your OpenRouter key:
   - `OPENROUTER_API_KEY=sk-or-...`
5. Run:
   - `python main.py`

## Submission Note
I am most proud of the prompt iteration and hallucination control logic. With more time, I would add automated evaluation and retrieval reranking.

