RAG-Based Question Answering System on Ambedkar’s Speech

This project implements a Retrieval-Augmented Generation (RAG) system using the provided Ambedkar Speech PDF.
The system extracts text from the document, generates embeddings, retrieves relevant information, and answers user questions using a local LLM through Ollama.

This work is completed as part of the KalpIT Internship Assignment Test.


Project Overview

This system enables:

Extraction of text from a PDF

Chunking of text into smaller sections

Generation of embeddings using a transformer model

Retrieval of similar chunks based on a user query

Passing retrieved context to an LLM for grounded answers

Preventing hallucination by answering only from the document

Providing a simple command-line interface for interaction


Project Structure

Ambedkar-RAG-Assignment/
│
├── main.py                  # Main RAG implementation
├── speech.pdf               # Source document
├── speech.txt               # Extracted text (auto-generated)
├── chunks.json              # Saved text chunks
├── embeddings.npy           # Saved vector embeddings
├── venv/                    # Virtual environment
└── README.md                # Documentation


Installation & Setup

Create and activate a virtual environment:
python -m venv venv
venv\Scripts\Activate.ps1

Install dependencies
pip install --upgrade pip
pip install sentence-transformers pypdf requests scikit-learn numpy tf-keras


Install and set up Ollama

Download from: https://ollama.com


Pull a local model: ollama pull mistral

Ensure the Ollama server is running:
ollama serve


Running the System:
python main.py

You will see:
System ready. Type a question (or 'exit').

Ask questions related to the Ambedkar speech.

Example:

Question: What does Ambedkar say about equality?


If the answer does not exist in the document, the system will respond:

I don't know based on the provided text.

 How the RAG Pipeline Works

PDF Extraction – Extracts text from speech.pdf.

Chunking – Splits text into overlapping fixed-size chunks.

Embedding Generation – Converts chunks into vector embeddings.

Vector Search – Retrieves the top-k similar chunks based on cosine similarity.

Context Construction – Combines chunks into a prompt for the LLM.

LLM Response – Ollama model generates grounded answers.

Persistence – Embeddings and chunks are saved for reuse.


 Testing

Try asking:

 Answerable questions

“What issues did Ambedkar highlight in the speech?”

“What values does Ambedkar emphasise?”

 Unanswerable questions (should say I don't know based on the provided text)

“Where was Ambedkar born?”

“What are Ambedkar’s educational qualifications?”

 Why This Implementation Avoids ChromaDB

The assignment only requires vector retrieval, not a specific database.
Using scikit-learn for similarity search provides:

Faster setup

Fewer dependency issues

Fully valid vector search behavior

Thus, it meets all assignment requirements.



Requirements Fulfilled

 PDF extraction
 Chunking
 Embedding generation
 Vector retrieval
 LLM-based answering (via Ollama)
 Hallucination prevention
 Simple user interface
 Clear and modular code structure

 Future Enhancements

Web UI (Streamlit)

Architecture diagram

REST API

Docker container

Extended evaluation metrics