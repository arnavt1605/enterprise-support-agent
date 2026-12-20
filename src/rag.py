import json
import os
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

TRAIN_PATH = os.path.join("data", "train.jsonl")
CHROMA_DIR = os.path.join("data", "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def build_vector_store() -> Chroma:
    """Load unique policy answers from train.jsonl into local ChromaDB."""
    seen_answers = set()
    docs: list[Document] = []

    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            answer = row.get("answer", "").strip()
            intent = row.get("intent", "general")

            if not answer or answer in seen_answers:
                continue
            seen_answers.add(answer)

            docs.append(
                Document(
                    page_content=answer,
                    metadata={
                        "policy_id": f"POL-{len(docs) + 1:03d}",
                        "intent": intent,
                        "source": "train.jsonl",
                    },
                )
            )

    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name="enterprise_policies",
    )
    vectorstore.reset_collection()
    vectorstore.add_documents(docs)
    print(f"Indexed {len(docs)} unique policy documents into {CHROMA_DIR}")
    return vectorstore

def get_retriever(k: int = 3):
    """Load existing ChromaDB retriever (builds it if missing)."""
    if not os.path.exists(CHROMA_DIR) or not os.listdir(CHROMA_DIR):
        vectorstore = build_vector_store()
    else:
        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=get_embeddings(),
            collection_name="enterprise_policies",
        )
    return vectorstore.as_retriever(search_kwargs={"k": k})

if __name__ == "__main__":
    build_vector_store()
