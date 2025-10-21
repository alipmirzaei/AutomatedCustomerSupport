---

# RAG-Based Support Chatbot with DSPy, ChromaDB, and GitHub AI

This project implements a complete Retrieval-Augmented Generation (RAG) pipeline to create an intelligent support chatbot. The system leverages past chat conversations to provide contextually relevant answers to user queries. The primary components include data preprocessing, vector database indexing, a RAG-powered chatbot (available for both Telegram and terminal), and a robust evaluation framework using the `ragas` library.

The core of the application is built using the **DSPy** framework for structured prompting and retrieval, **ChromaDB** as the vector store, **Sentence-Transformers** for generating embeddings, and a large language model accessed via the **GitHub AI** endpoint.

---

## 📖 Project Overview & Workflow

The project follows a systematic, multi-stage pipeline:

1.  **⚙️ Data Preprocessing (`preprocessingdb.py`)**:
    -   Raw chat logs from `.txt` files are parsed.
    -   Irrelevant metadata (IPs, timestamps, system messages) is filtered out.
    -   Sensitive information (emails, phone numbers, IP addresses) is anonymized.
    -   Consecutive messages from the same speaker are grouped into conversational blocks.
    -   The script structures the data into `(User Messages, Support Messages)` pairs and saves it to an Excel file.

2.  **💾 Vector Database Indexing (`index_chats.py`)**:
    -   The processed Excel file is loaded.
    -   A staggered pairing logic is applied, where each user message at row `i` is paired with the corresponding support response at row `i+1`.
    -   These pairs are converted into text embeddings using a `SentenceTransformer` model.
    -   The embeddings, along with their text and metadata, are indexed into a persistent **ChromaDB** vector store for efficient retrieval.

3.  **🤖 RAG Chatbot Application (`ragSupport.py` & `ragSupportTv.py`)**:
    -   A user's question is received via a Telegram bot or a terminal interface.
    -   The question is used to query the ChromaDB to retrieve the most relevant past conversations (contexts).
    -   The question, conversation history, and retrieved contexts are passed to a powerful LLM (via the GitHub AI endpoint) using a structured **DSPy** program.
    -   The LLM generates a context-aware answer, which is then sent back to the user.
    -   A fallback mechanism is included to answer questions using only the LLM and conversation history if the RAG pipeline fails.

4.  **🧪 Evaluation (`ragSupportEval.py` & `modelEvaluation.py`)**:
    -   The system's performance is quantitatively measured using a predefined set of evaluation questions (`evaluation_questions.json`).
    -   `ragSupportEval.py` generates model answers and retrieves contexts for each question, saving them to an output file.
    -   `modelEvaluation.py` uses the **ragas** library to compare the generated answers against the ground truth and contexts, calculating key RAG metrics.

---

## 📂 File Descriptions

-   `preprocessingdb.py`: Script to clean, anonymize, and structure raw chat logs into a usable Excel format.
-   `index_chats.py`: Script to create vector embeddings from the processed chats and store them in ChromaDB.
-   `ragSupport.py`: The main application file for the **Telegram bot**.
-   `ragSupportTv.py`: A **terminal-based version** of the chat application for local testing and interaction.
-   `ragSupportEval.py`: Generates answers from the RAG model for a batch of evaluation questions.
-   `modelEvaluation.py`: Evaluates the generated answers using the `ragas` framework, providing metrics on performance.
-   `evaluation_questions.json`: A JSON file containing question/ground-truth pairs used to evaluate the model's performance.

---

## 🛠️ Setup and Usage

Follow these steps to set up and run the project locally.

### 1. Prerequisites
- Python 3.8+
- Access to the GitHub AI endpoint.

### 2. Environment Variables
You must set the following environment variables. You can create a `.env` file and use a library like `python-dotenv` or set them directly in your shell.

```sh
# Required for Telegram Bot and GitHub AI LLM
TELEGRAM_BOT_TOKEN="your_telegram_bot_token"
GITHUB_TOKEN="your_github_personal_access_token_with_ai_scope"

# --- Optional Configurations ---

# Path to the raw chat data and the processed Excel file
DATA_DIR="C:/Files/RAG_Project/DB/chat_data"
OUTPUT_EXCEL="anonymized_chat_pairs.xlsx"
EXCEL_FILE_PATH="anonymized_chat_pairs.xlsx"

# LLM, Embedding, and DB configurations
GITHUB_AI_MODEL_NAME_FOR_ENDPOINT="openai/gpt-4o"
EMBEDDING_MODEL_NAME="paraphrase-multilingual-mpnet-base-v2"
CHROMA_DB_PATH="./chroma_db_chat"
COLLECTION_NAME="chat_support"

# RAG and Conversation settings
N_RETRIEVAL_RESULTS=3
MAX_HISTORY_LENGTH=50
CHROMA_BATCH_SIZE=5000
```

### 3. Installation
Clone the repository and install the required Python packages:
```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
pip install -r requirements.txt  # Or install manually:
pip install pandas sentence-transformers chromadb python-telegram-bot "dspy-ai[chroma,openai]" openai ragas datasets openpyxl
```

### 4. How to Run
Follow the pipeline steps in order:

**Step 1: Preprocess Raw Data**
Place your raw `.txt` chat files in the directory specified by `DATA_DIR` and run:
```bash
python preprocessingdb.py
```This will generate the `anonymized_chat_pairs.xlsx` file.

**Step 2: Index Data into ChromaDB**
Run the indexing script to create and populate the vector database:
```bash
python index_chats.py
```
This will create a `chroma_db_chat` directory containing the vector store.

**Step 3: Run the Chatbot**
You can either start the Telegram bot or use the terminal version.

*To run the Telegram bot:*
```bash
python ragSupport.py
```

*To run the terminal-based chat client:*
```bash
python ragSupportTv.py
```
You can interact with the bot directly in your console. Type `/help` for commands.

**Step 4: Evaluate the RAG System**
First, create an input file (e.g., `input_eval.json`) with your evaluation questions and ground truths.

*Generate model responses:*
```bash
python ragSupportEval.py input_eval.json output_result.json
```
This will populate `output_result.json` with the model's answers and retrieved contexts.

*Calculate RAGS metrics:*
```bash
python modelEvaluation.py output_result.json
```
This will print a table with detailed evaluation scores.

---
## 🧪 Evaluation Metrics

The evaluation is performed using the `ragas` library, which provides insights into the performance of the RAG pipeline across several dimensions:

| Metric              | Description                                                                          | Ideal Score |
| ------------------- | ------------------------------------------------------------------------------------ | ----------- |
| `faithfulness`      | Measures how factually accurate the generated answer is based on the retrieved contexts. | High (→ 1)  |
| `answer_relevancy`  | Assesses how relevant the answer is to the original question.                        | High (→ 1)  |
| `context_precision` | Measures the signal-to-noise ratio of the retrieved contexts.                        | High (→ 1)  |
| `context_recall`    | Measures if all necessary information to answer the question was retrieved.            | High (→ 1)  |
| `answer_correctness`| Compares the generated answer against the ground truth for factual correctness.        | High (→ 1)  |
| `answer_similarity` | Measures the semantic similarity between the generated answer and the ground truth.    | High (→ 1)  |