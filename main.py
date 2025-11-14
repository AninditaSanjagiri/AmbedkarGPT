"""
AmbedkarGPT-Intern-Task — main.py
Compatible with Python 3.12 + latest LangChain + latest langchain-community
"""

import argparse
import os

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough


def build_vectorstore(speech_path: str, persist_directory="chroma_db") -> Chroma:
    """Load, split, embed and store text in Chroma. Reuse if already built."""

    if os.path.exists(persist_directory) and any(os.scandir(persist_directory)):
        print(f"Loading existing Chroma DB from {persist_directory}...")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        return Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )

    print("Building vectorstore...")
    loader = TextLoader(speech_path, encoding="utf-8")
    docs = loader.load()

    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vectordb.persist()
    print("Vectorstore ready.")
    return vectordb


def create_rag_chain(vectordb: Chroma):
    """Build a modern LCEL RAG chain."""
    llm = Ollama(model="mistral")
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    prompt = PromptTemplate.from_template(
        """Use ONLY the context below to answer the question.
If the answer is not in the text, say "The speech does not contain that information."

Context:
{context}

Question:
{question}

Answer:"""
    )

    # Build chain: retrieve → format prompt → llm
    rag_chain = (
        RunnableParallel(
            context=retriever,
            question=RunnablePassthrough()
        )
        | prompt
        | llm
    )

    return rag_chain


def run_interactive(rag_chain):
    print("\nAmbedkarGPT — Ask about the speech. Type 'exit' to quit.\n")
    while True:
        q = input("Question: ").strip()
        if q.lower() in ("exit", "quit"):
            break

        ans = rag_chain.invoke(q)
        print("\nAnswer:\n", ans, "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str)
    parser.add_argument("--speech", type=str, default="speech.txt")
    parser.add_argument("--persist-dir", type=str, default="chroma_db")
    args = parser.parse_args()

    if not os.path.exists(args.speech):
        print(f"Error: {args.speech} not found.")
        return

    vectordb = build_vectorstore(args.speech, args.persist_dir)
    rag_chain = create_rag_chain(vectordb)

    if args.query:
        print(rag_chain.invoke(args.query))
    else:
        run_interactive(rag_chain)


if __name__ == "__main__":
    main()
