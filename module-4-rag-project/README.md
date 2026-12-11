# Chat With Your Documents – RAG Application

## Project Overview
This project is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their content.

The application retrieves relevant information from the uploaded documents and uses Google's Gemini model to generate answers based on the retrieved content.

## Features
- Upload PDF documents.
- Extract text from PDF files.
- Split documents into smaller chunks.
- Generate embeddings using Gemini.
- Store and search document embeddings using ChromaDB.
- Retrieve relevant information based on user questions.
- Generate answers using Gemini.
- Display source document information.

## Technologies Used
- Python
- Streamlit
- Google Gemini API
- ChromaDB
- PyPDF
- Python-dotenv

## How to Run the Project

### 1. Clone the repository
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Configure the API key

Create a `.env` file and add:

```env
GEMINI_API_KEY=your_api_key_here
```

Replace `your_api_key_here` with your own Gemini API key.

### 4. Run the application
```bash
python -m streamlit run app.py
```

## Project Purpose
This project demonstrates the practical implementation of Retrieval-Augmented Generation (RAG), document embeddings, semantic search, and vector databases.