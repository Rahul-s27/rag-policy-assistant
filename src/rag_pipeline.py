import os
import requests
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv, find_dotenv
from src.prompts import IMPROVED_PROMPT

load_dotenv()


def load_documents():
    """
    Loads and cleans all policy text documents from data/raw.
    Returns a list of dictionaries with text and source metadata.
    """

    documents = []
    data_path = Path("data/raw")

    for file in data_path.iterdir():
        if file.suffix == ".txt":
            raw_text = file.read_text(encoding="utf-8")

            # Basic cleaning: normalize whitespace
            cleaned_text = " ".join(raw_text.split())

            documents.append({
                "text": cleaned_text,
                "source": file.name
            })

    return documents


def chunk_documents(documents):
    """
    Splits each document into overlapping chunks.
    Returns a list of chunks with source metadata.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = []

    for doc in documents:
        split_texts = splitter.split_text(doc["text"])

        for i, chunk in enumerate(split_texts):
            chunks.append({
                "text": chunk,
                "source": doc["source"],
                "chunk_id": i
            })

    return chunks


def build_vector_store(chunks):
    """
    Creates embeddings using a local open-source model and stores them in a FAISS vector database.
    Returns a vector store instance.
    """

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    texts = [chunk["text"] for chunk in chunks]
    metadatas = [
        {
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
        }
        for chunk in chunks
    ]

    vectorstore = FAISS.from_texts(
        texts=texts,
        embedding=embedding_model,
        metadatas=metadatas,
    )

    return vectorstore


def retrieve_context(vectorstore, query, k=4, score_threshold=0.5):
    """
    Retrieves top-k chunks and filters out low-relevance results using FAISS scores.
    Note: lower FAISS score indicates higher similarity.
    """
    results_with_scores = vectorstore.similarity_search_with_score(query, k=k)

    filtered_docs = []
    for doc, score in results_with_scores:
        if score < score_threshold:
            filtered_docs.append(doc)

    return filtered_docs


def build_context(retrieved_docs):
    """
    Converts retrieved documents into a single context string for the LLM prompt.
    """
    context_blocks = []

    for doc in retrieved_docs:
        block = f"[Source: {doc.metadata['source']}]\n{doc.page_content}"
        context_blocks.append(block)

    return "\n\n".join(context_blocks)


def call_openrouter(prompt):
    """
    Sends a prompt to OpenRouter and returns the model response.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        # Attempt to load from .env in project root explicitly
        load_dotenv(dotenv_path=Path.cwd() / ".env", override=True)
        api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        # Fallback: search for .env using find_dotenv
        env_path = find_dotenv(usecwd=True)
        if env_path:
            load_dotenv(env_path, override=True)
            api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not found in environment")

    response = requests.post(
        url="https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost",
            "X-Title": "rag-policy-assistant",
        },
        json={
            "model": "meta-llama/llama-3.3-70b-instruct:free",
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
        },
        timeout=60,
    )

    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def generate_answer(vectorstore, question):
    """
    Full RAG pipeline: retrieve → prompt → OpenRouter → answer
    """
    print(f"\n[USER QUESTION] {question}")
    retrieved_docs = retrieve_context(vectorstore, question)

    if not retrieved_docs:
        print("[INFO] No relevant documents found.")
        return "The provided documents do not contain this information."

    context = build_context(retrieved_docs)
    prompt = IMPROVED_PROMPT.format(context=context, question=question)
    print(f"[INFO] Retrieved {len(retrieved_docs)} chunks.")
    answer = call_openrouter(prompt)
    print("[INFO] Answer generated.")
    return answer
