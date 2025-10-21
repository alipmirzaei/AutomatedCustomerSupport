import logging
import os
import json
import argparse
import time # Added for sleeping
import dspy
from dspy.retrieve.chromadb_rm import ChromadbRM
from sentence_transformers import SentenceTransformer
import chromadb
import types
from openai import OpenAI

# Configurations________________________________________________________________________________________

# Global Variables
try:
    GITHUB_TOKEN = os.environ["GITHUB_TOKEN"]
except KeyError:
    logging.error("FATAL: GITHUB_TOKEN environment variable not set.")
    exit("Please set the GITHUB_TOKEN environment variable for GitHub AI.")

# GitHub AI Configuration
GITHUB_AI_MODEL_NAME_FOR_ENDPOINT = os.getenv("GITHUB_AI_MODEL_NAME_FOR_ENDPOINT", "openai/gpt-4o")
GITHUB_AI_BASE_URL = "https://models.github.ai/inference"
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.7))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 1024))
LLM_TOP_P = float(os.getenv("LLM_TOP_P", 1.0))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", 180))

# RAG / DSPy Configuration
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "paraphrase-multilingual-mpnet-base-v2")
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db_chat")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "chat_support")
N_RETRIEVAL_RESULTS = int(os.getenv("N_RETRIEVAL_RESULTS", 3))

# Enable logging________________________________________________________________________________________
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logging.getLogger("httpx").setLevel(logging.WARNING) # Reduce httpx noise
logger = logging.getLogger(__name__)


# Initialize RAG Components_____________________________________________________________________________
rag_embedding_model = None
rag_chroma_client = None
try:
    logger.info(f"Loading embedding model for DSPy RM: {EMBEDDING_MODEL_NAME}")
    rag_embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    logger.info("Embedding model loaded.")

    logger.info(f"Initializing ChromaDB client from path: {CHROMA_DB_PATH}")
    rag_chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    try:
        test_collection = rag_chroma_client.get_collection(name=COLLECTION_NAME)
        count = test_collection.count()
        logger.info(f"ChromaDB Collection '{COLLECTION_NAME}' found with {count} items.")
        if count == 0:
            logger.warning(f"ChromaDB collection '{COLLECTION_NAME}' is empty. RAG might not retrieve relevant documents.")
    except Exception as e:
        logger.error(f"Could not confirm or access ChromaDB collection '{COLLECTION_NAME}': {e}")
        logger.warning(f"Chroma collection '{COLLECTION_NAME}' not found or error accessing. RAG may be impaired.")

except Exception as e:
    logger.error(f"FATAL: Failed to initialize base components needed for DSPy RAG: {e}", exc_info=True)
    rag_embedding_model = None
    rag_chroma_client = None

# DSPy Configuration____________________________________________________________________________________
github_ai_lm = None
chroma_retriever = None
rag_program_available = False

# Initialize GitHub AI Client (for fallback, uses OpenAI library directly)
try:
    fallback_github_ai_client = OpenAI(
        base_url=GITHUB_AI_BASE_URL,
        api_key=GITHUB_TOKEN,
        timeout=REQUEST_TIMEOUT,
    )
    logger.info(f"GitHub AI client for fallback initialized (Model: {GITHUB_AI_MODEL_NAME_FOR_ENDPOINT}, Base URL: {GITHUB_AI_BASE_URL})")
except Exception as e:
    logger.error(f"Failed to initialize GitHub AI client for fallback: {e}")
    fallback_github_ai_client = None

# Initialize DSPy
if rag_embedding_model and rag_chroma_client:
    try:
        logger.info("Configuring DSPy...")
        dspy_lm_model_string_for_litellm = f"custom_openai/{GITHUB_AI_MODEL_NAME_FOR_ENDPOINT}"
        logger.info(f"Preparing DSPy LM model string for LiteLLM: '{dspy_lm_model_string_for_litellm}'")

        github_ai_lm = dspy.LM(
            model=dspy_lm_model_string_for_litellm,
            api_base=GITHUB_AI_BASE_URL,
            api_key=GITHUB_TOKEN,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            top_p=LLM_TOP_P,
        )
        logger.info(f"DSPy LM (via LiteLLM) configured for model string '{dspy_lm_model_string_for_litellm}' at API base '{GITHUB_AI_BASE_URL}'")

        logger.info("Configuring Retrieval Model...")
        chroma_retriever = ChromadbRM(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DB_PATH,
            embedding_function=lambda texts: rag_embedding_model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False
            ).tolist()
        )
        logger.info(f"DSPy ChromadbRM configured for collection '{COLLECTION_NAME}'")

        dspy.configure(lm=github_ai_lm, rm=chroma_retriever)
        logger.info("DSPy configured successfully.")
        rag_program_available = True

    except Exception as e:
        logger.error(f"FATAL: Failed to configure DSPy settings: {e}", exc_info=True)
        github_ai_lm = None
        chroma_retriever = None
else:
    logger.error("FATAL: Cannot configure DSPy because RAG components failed to initialize.")


# Define DSPy Signatures for RAG_________________________________________________________________________
class GenerateAnswer(dspy.Signature):
    """Answer the user's question concisely and helpfully in Persian, based on the provided context from past support interactions and the current conversation history."""
    context = dspy.InputField(desc="Relevant passages retrieved from past support interactions.")
    history = dspy.InputField(desc="The recent turns of the current conversation (User/Assistant format).")
    question = dspy.InputField(desc="The user's current question.")
    answer = dspy.OutputField(desc="A concise and helpful answer in Persian, addressing the user's question.")

# Fallback System Prompt
FALLBACK_SYSTEM_PROMPT = "You are a helpful assistant. Answer the user's question concisely and helpfully in Persian, based on the current conversation history."


# Define DSPy RAG Module_________________________________________________________________________________
class RAG(dspy.Module):
    def __init__(self, num_passages=N_RETRIEVAL_RESULTS):
        super().__init__()
        if not dspy.settings.rm:
            logger.warning("DSPy Retrieval Model (rm) not configured in dspy.settings. RAG module might not retrieve.")
        if not dspy.settings.lm:
             raise ValueError("DSPy Language Model (lm) not configured in dspy.settings.")
        self.retrieve = dspy.Retrieve(k=num_passages)
        self.generate_answer = dspy.Predict(GenerateAnswer)

    def forward(self, question, history):
        context_list = []
        if dspy.settings.rm:
            retrieved_docs = self.retrieve(question)
            context_list = [str(doc) for doc in retrieved_docs.passages if doc is not None]
        else:
            logger.warning("Skipping retrieval as DSPy RM is not configured.")

        context_str = "\n---\n".join(context_list)
        prediction = self.generate_answer(context=context_str, history=history, question=question)
        answer_text = prediction.answer if hasattr(prediction, 'answer') else str(prediction)
        return types.SimpleNamespace(context=context_list, answer=answer_text)


# Instantiate the DSPy RAG program_______________________________________________________________________
rag_program = None
if rag_program_available:
    try:
        rag_program = RAG(num_passages=N_RETRIEVAL_RESULTS)
        logger.info("DSPy RAG program instantiated successfully.")
    except Exception as e:
        logger.error(f"Failed to instantiate DSPy RAG program: {e}", exc_info=True)
        rag_program_available = False
else:
     logger.warning("DSPy RAG program cannot be instantiated because DSPy configuration failed or RAG components are missing.")


# Helper Function to Format History______________________________________________________________________
def format_history_for_dspy(history: list) -> str:
    prompt = ""
    for msg in history:
        role = msg.get("role", "user")
        content = msg.get("content", "").strip()
        if not content: continue
        if role == "user":
            prompt += f"User: {content}\n"
        elif role == "assistant":
            prompt += f"Assistant: {content}\n"
        else:
            prompt += f"{role.capitalize()}: {content}\n"
    return prompt.strip()


# Fallback GitHub AI Interaction Function________________________________________________________________
def get_github_ai_response(chat_history: list, user_question: str) -> str | None:
    if not fallback_github_ai_client:
        logger.error("Fallback GitHub AI client is not initialized.")
        return "متاسفانه، مدل هوش مصنوعی (پشتیبان) در حال حاضر به دلیل خطای داخلی در دسترس نیست."

    messages = [{"role": "system", "content": FALLBACK_SYSTEM_PROMPT}]
    for msg in chat_history:
        if isinstance(msg, dict) and "role" in msg and "content" in msg:
            messages.append({"role": msg["role"], "content": msg["content"]})
        else:
            logger.warning(f"Skipping malformed history message during fallback: {msg}")
    messages.append({"role": "user", "content": user_question})

    log_question = user_question if len(user_question) < 100 else f"{user_question[:100]}..."
    logger.info(f"Sending fallback prompt to GitHub AI ({GITHUB_AI_MODEL_NAME_FOR_ENDPOINT}): '{log_question}' with {len(chat_history)} history messages.")

    try:
        response = fallback_github_ai_client.chat.completions.create(
            model=GITHUB_AI_MODEL_NAME_FOR_ENDPOINT,
            messages=messages,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            top_p=LLM_TOP_P
        )
        if response.choices and response.choices[0].message and response.choices[0].message.content:
            content = response.choices[0].message.content
            logger.info(f"Received fallback response from GitHub AI: '{content[:100]}...'")
            return content.strip()
        else:
            logger.warning(f"Fallback GitHub AI response missing expected content: {response}")
            return "متاسفانه، پاسخی با فرمت غیرمنتظره یا خالی از هوش مصنوعی (پشتیبان) دریافت شد."
    except Exception as e:
        logger.error(f"Error communicating with GitHub AI API (fallback): {e}", exc_info=True)
        return f"متاسفانه، هنگام ارتباط با مدل هوش مصنوعی (پشتیبان) خطایی رخ داد."


# Core Message Processing Logic (used by batch processing)________________________________________________
def process_message(user_message: str, current_chat_history_list: list) -> tuple[str | None, list | None]:
    response_text = None
    retrieved_contexts_for_log = None

    if rag_program_available and rag_program:
        try:
            formatted_history_for_dspy = format_history_for_dspy(current_chat_history_list)
            history_log_snippet = "empty history" if not formatted_history_for_dspy else \
                                  (formatted_history_for_dspy if len(formatted_history_for_dspy) < 150 else f"{formatted_history_for_dspy[:150]}...")
            log_user_message = user_message if len(user_message) < 150 else f"{user_message[:150]}..."
            logger.info(f"Running DSPy RAG for question: '{log_user_message}' with {history_log_snippet}")

            prediction_output = rag_program(question=user_message, history=formatted_history_for_dspy)
            response_text = prediction_output.answer
            retrieved_contexts_for_log = prediction_output.context

            log_response_text = response_text if len(response_text) < 150 else f"{response_text[:150]}..."
            logger.info(f"DSPy generated answer: {log_response_text}")

        except Exception as e:
            logger.error(f"Error executing DSPy RAG program: {e}", exc_info=True)
            response_text = get_github_ai_response(current_chat_history_list, user_message)
    else:
        logger.warning(f"DSPy RAG not available. Using direct GitHub AI call (no retrieval).")
        response_text = get_github_ai_response(current_chat_history_list, user_message)

    if not response_text:
        response_text = "متاسفانه، در حال حاضر نتوانستم پاسخی از مدل دریافت کنم. لطفاً بعداً دوباره امتحان کنید."

    return response_text, retrieved_contexts_for_log


# Batch Processing Function________________________________________________________________________________
def process_evaluation_file(input_filepath: str, output_filepath: str):
    """
    Loads questions from input_filepath, gets answers from the RAG model,
    and saves the questions, ground_truths, answers, and contexts to output_filepath.
    """
    try:
        with open(input_filepath, 'r', encoding='utf-8') as f:
            evaluation_data = json.load(f)
        logger.info(f"Successfully loaded {len(evaluation_data)} items from {input_filepath}")
    except FileNotFoundError:
        logger.error(f"Input file not found: {input_filepath}")
        print(f"خطا: فایل ورودی یافت نشد: {input_filepath}")
        return
    except json.JSONDecodeError:
        logger.error(f"Error decoding JSON from file: {input_filepath}")
        print(f"خطا: در خواندن فایل JSON مشکلی پیش آمد: {input_filepath}")
        return
    except Exception as e:
        logger.error(f"An unexpected error occurred while loading {input_filepath}: {e}")
        print(f"خطای غیرمنتظره هنگام بارگذاری {input_filepath}: {e}")
        return

    results = []
    total_items = len(evaluation_data)

    for i, item in enumerate(evaluation_data):
        logger.info(f"Processing item {i+1}/{total_items}...")
        question = item.get("question")
        # ground_truth = item.get("ground_truth") # Keep ground_truth for the output file

        if not question:
            logger.warning(f"Skipping item {i+1} due to missing 'question' field: {item}")
            # Ensure all expected fields are present even if skipping
            item["answer"] = "Skipped - No question provided"
            item["contexts"] = []
            results.append(item)
            continue

        chat_history_for_this_question = [] # Empty history for independent evaluation

        bot_answer, retrieved_contexts = process_message(question, chat_history_for_this_question)

        log_user_message = question if len(question) < 150 else f"{question[:150]}..."
        if retrieved_contexts:
            logger.info(f"For question '{log_user_message}', RAG retrieved {len(retrieved_contexts)} passages:")
            for j, doc_text in enumerate(retrieved_contexts):
                doc_snippet = str(doc_text)[:200] + "..." if len(str(doc_text)) > 200 else str(doc_text)
                logger.info(f"  Retrieved Doc {j+1}: {doc_snippet}")
        elif rag_program_available:
             logger.info(f"For question '{log_user_message}', RAG retrieved 0 passages or an issue occurred during retrieval display.")

        item["answer"] = bot_answer
        item["contexts"] = retrieved_contexts if retrieved_contexts is not None else []
        results.append(item)
        logger.info(f"Finished processing item {i+1}/{total_items}.")

        # Wait for 1 minute after every 10 questions
        if (i + 1) % 10 == 0 and (i + 1) < total_items: # (i+1) < total_items to avoid waiting after the last item
            logger.info(f"Processed {i + 1} items. Waiting for 1 minute before continuing...")
            print(f"پردازش {i + 1} مورد انجام شد. ۱ دقیقه صبر قبل از ادامه...")
            time.sleep(60) # Wait for 60 seconds

    try:
        with open(output_filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=4)
        logger.info(f"Successfully saved {len(results)} processed items to {output_filepath}")
        print(f"فایل خروجی با موفقیت در {output_filepath} ذخیره شد.")
    except Exception as e:
        logger.error(f"An error occurred while saving the output file {output_filepath}: {e}", exc_info=True)
        print(f"خطا در ذخیره فایل خروجی {output_filepath}: {e}")


# Main Function to Run the Script___________________________________________________________________________
def main() -> None:
    parser = argparse.ArgumentParser(description="Process questions from a JSON file using a RAG model and save results.")
    parser.add_argument("input_file", help="Path to the input JSON file containing questions and ground truths.")
    parser.add_argument("output_file", help="Path to save the output JSON file with answers and contexts.")
    args = parser.parse_args()

    logger.info("--- Starting RAG Batch Processing ---")
    logger.info(f"Using LLM for DSPy/Fallback: {GITHUB_AI_MODEL_NAME_FOR_ENDPOINT} via {GITHUB_AI_BASE_URL}")
    logger.info(f"Using Embedding Model: {EMBEDDING_MODEL_NAME}")
    logger.info(f"Chroma DB Path: {CHROMA_DB_PATH}, Collection: {COLLECTION_NAME}")
    logger.info(f"DSPy RAG Status: {'ENABLED' if rag_program_available else 'DISABLED'}")

    if not fallback_github_ai_client:
        logger.warning("Fallback GitHub AI client FAILED to initialize. Fallback functionality will be impaired.")
    if not rag_program_available and not fallback_github_ai_client :
        logger.critical("Neither RAG program nor Fallback AI client are available. Cannot process messages.")
        print("خطای بحرانی: نه برنامه RAG و نه کلاینت پشتیبان در دسترس نیستند. امکان پردازش پیام‌ها وجود ندارد.")
        return
    if not rag_embedding_model or not rag_chroma_client:
         logger.warning("One or more RAG components (embedding model, Chroma client) failed to initialize. RAG will be disabled or impaired.")


    process_evaluation_file(args.input_file, args.output_file)

    logger.info("Batch processing finished.")

if __name__ == "__main__":
    main()