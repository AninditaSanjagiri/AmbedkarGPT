# AmbedkarGPT

This repository is part of the internship task for Kalpit Private Limited.

A minimal LangChain + ChromaDB + HuggingFaceEmbeddings + Ollama prototype that implements a command-line RAG (retrieval-augmented generation) Q&A system over a short speech excerpt by Dr. B.R. Ambedkar.

This project demonstrates the core components of a RAG pipeline using only local tools (no API keys, no cloud services).

---

## Repository Contents
- `main.py` — the Python script implementing the complete RAG pipeline and command-line interface.
- `requirements.txt` — Python dependencies required to run the project.
- `speech.txt` — the provided speech excerpt.
- `.gitignore` — to keep the repo clean.
- `README.md` — this file.

---

## What this project does

The RAG pipeline performs the following:

1. Loads `speech.txt`.
2. Splits text into small chunks using `CharacterTextSplitter`.
3. Creates embeddings using the model  
   `sentence-transformers/all-MiniLM-L6-v2`.
4. Stores and retrieves embeddings using **ChromaDB**.
5. Retrieves the most relevant chunks for any user question.
6. Passes retrieved context + query into **Ollama (Mistral 7B)**.
7. Outputs an answer directly in the command line.

Everything runs **locally** — no API keys, no accounts.

---

## Prerequisites

- **Python 3.12 or above**  
- **Ollama installed**, with the Mistral model pulled:

```bash
ollama pull mistral
```

---

## Setup Instructions

### 1. Create and activate a virtual environment

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS / Linux
source venv/bin/activate
```

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Run the program

```bash
python main.py
```

You will see a prompt:

```
AmbedkarGPT — Ask about the speech. Type 'exit' to quit.
```

Ask any question related to the speech and the system will answer using the retrieved context.

---

## Notes

- ChromaDB auto-persists embeddings to `./chroma_db` on first run.
- The first run may take a minute as it downloads the HuggingFace embedding model.
- Ollama must be running in the background for the LLM to respond.
- This is a functional prototype meant to demonstrate understanding of the RAG pipeline structure.

---

## License
This project is submitted as part of the Kalpit Pvt Ltd AI Intern selection process and is intended for educational and demonstration purposes.
