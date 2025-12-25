import json
from dotenv import load_dotenv
from src.rag_pipeline import (
    load_documents,
    chunk_documents,
    build_vector_store,
    generate_answer,
)

load_dotenv()

docs = load_documents()
chunks = chunk_documents(docs)
vectorstore = build_vector_store(chunks)

with open("evaluation/questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

print("\n--- Evaluation Results ---\n")

for q in questions:
    print(f"Q{q['id']}: {q['question']}")
    answer = generate_answer(vectorstore, q["question"])
    print("Answer:")
    print(answer)
    print("-" * 80)

