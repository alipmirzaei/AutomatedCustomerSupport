import logging
import os
import json
# Removed telegram imports
import dspy
from dspy.retrieve.chromadb_rm import ChromadbRM
from sentence_transformers import SentenceTransformer
import chromadb
import types
from openai import OpenAI

# Configurations________________________________________________________________________________________

# Global Variables
# Removed TELEGRAM_BOT_TOKEN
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

# Conversation History Configuration
MAX_HISTORY_LENGTH = int(os.getenv("MAX_HISTORY_LENGTH", 50)) # Max messages (user + bot pairs count as 2)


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
        raise ValueError(f"Chroma collection '{COLLECTION_NAME}' not found or error accessing. Ensure it exists and run indexing first.")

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
        # Configure Language Model
        logger.info("Configuring DSPy...")

        # we need to prefix it with "custom_openai/" For LiteLLM (used by dspy.LM).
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

        # Configure Retrieval Model
        logger.info("Configuring Retrieval Model...")

        chroma_retriever = ChromadbRM(
            collection_name=COLLECTION_NAME,
            persist_directory=CHROMA_DB_PATH,
            embedding_function=lambda texts: rag_embedding_model.encode(
                texts,
                convert_to_numpy=True, # SentenceTransformer default is numpy array
                show_progress_bar=True # Set to False if too noisy in terminal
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
            raise ValueError("DSPy Retrieval Model (rm) not configured in dspy.settings.")
        if not dspy.settings.lm:
             raise ValueError("DSPy Language Model (lm) not configured in dspy.settings.")
        self.retrieve = dspy.Retrieve(k=num_passages)
        self.generate_answer = dspy.Predict(GenerateAnswer)

    def forward(self, question, history):
        # Retrieve passages
        retrieved_docs = self.retrieve(question)
        # Ensure passages are strings, handle cases where they might not be
        context_list = [str(doc) for doc in retrieved_docs.passages if doc is not None]


        # Concatenate for prompt
        context_str = "\n---\n".join(context_list)

        # Call predictor and unpack
        prediction = self.generate_answer(context=context_str, history=history, question=question)

        # Extract answer text
        answer_text = prediction.answer if hasattr(prediction, 'answer') else str(prediction)

        # Return namespace with .context and .answer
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
    """Formats the history list into a single string for DSPy's 'history' input field."""
    prompt = ""
    for msg in history:
        role = msg.get("role", "user") # Default to user if role is missing
        content = msg.get("content", "").strip()
        if not content: continue # Skip empty messages
        if role == "user":
            prompt += f"User: {content}\n"
        elif role == "assistant":
            prompt += f"Assistant: {content}\n"
        else: # Handle other potential roles like 'system'
            prompt += f"{role.capitalize()}: {content}\n"
    return prompt.strip()


# Fallback GitHub AI Interaction Function________________________________________________________________
def get_github_ai_response(chat_history: list, user_question: str) -> str | None:
    """Sends prompt to the GitHub AI API (fallback using direct OpenAI client)."""
    if not fallback_github_ai_client:
        logger.error("Fallback GitHub AI client is not initialized.")
        return "متاسفانه، مدل هوش مصنوعی (پشتیبان) در حال حاضر به دلیل خطای داخلی در دسترس نیست." # Persian

    messages = [{"role": "system", "content": FALLBACK_SYSTEM_PROMPT}]
    # Append validated history messages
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
            return "متاسفانه، پاسخی با فرمت غیرمنتظره یا خالی از هوش مصنوعی (پشتیبان) دریافت شد." # Persian
    except Exception as e: # Catches API errors from openai library
        logger.error(f"Error communicating with GitHub AI API (fallback): {e}", exc_info=True)
        return f"متاسفانه، هنگام ارتباط با مدل هوش مصنوعی (پشتیبان) خطایی رخ داد." # Persian


# Core Message Processing Logic_________________________________________________________________________
def process_message(user_message: str, current_chat_history_list: list) -> tuple[str | None, list | None]:
    """
    Processes the user message using RAG or fallback and returns the response.
    Returns:
        tuple: (response_text, retrieved_contexts)
               retrieved_contexts is None if fallback is used or RAG fails to retrieve.
    """
    response_text = None
    retrieved_contexts_for_log = None

    if rag_program_available and rag_program:
        try:
            formatted_history_for_dspy = format_history_for_dspy(current_chat_history_list)
            log_formatted_history = formatted_history_for_dspy if len(formatted_history_for_dspy) < 150 else f"{formatted_history_for_dspy[:150]}..."
            log_user_message = user_message if len(user_message) < 150 else f"{user_message[:150]}..."
            logger.info(f"Running DSPy RAG for question: '{log_user_message}' with history: '{log_formatted_history}'")

            prediction_output = rag_program(question=user_message, history=formatted_history_for_dspy)
            response_text = prediction_output.answer
            retrieved_contexts_for_log = prediction_output.context

            log_response_text = response_text if len(response_text) < 150 else f"{response_text[:150]}..."
            logger.info(f"DSPy generated answer: {log_response_text}")

        except Exception as e:
            logger.error(f"Error executing DSPy RAG program: {e}", exc_info=True)
            print("Bot: مشکلی در پردازش پیشرفته رخ داد. در حال تلاش با روش ساده‌تر...") # Persian
            response_text = get_github_ai_response(current_chat_history_list, user_message)
    else:
        logger.warning(f"DSPy RAG not available. Using direct GitHub AI call (no retrieval).")
        response_text = get_github_ai_response(current_chat_history_list, user_message)

    if not response_text:
        response_text = "متاسفانه، در حال حاضر نتوانستم پاسخی از مدل دریافت کنم. لطفاً بعداً دوباره امتحان کنید." # Persian

    return response_text, retrieved_contexts_for_log


# Terminal Interaction Loop________________________________________________________________________________
def run_terminal_chat():
    """Runs the RAG chat application in the terminal."""
    print("--- RAG Chat Bot (Terminal Mode) ---")
    print(f"Model: {GITHUB_AI_MODEL_NAME_FOR_ENDPOINT}")
    rag_status = "enabled" if rag_program_available else "disabled"
    print(f"RAG Status: {rag_status.upper()}")
    print(f"Max history: {MAX_HISTORY_LENGTH // 2} turns.")
    print("Type /clear to clear history, /model for model info, /help for help, or /exit to quit.")
    print("------------------------------------")

    chat_history_list = []

    while True:
        try:
            user_input = input("You: ").strip()
        except EOFError: # Handle Ctrl+D
            print("\nBot: خداحافظ!") # Persian
            break
        except KeyboardInterrupt: # Handle Ctrl+C
            print("\nBot: خداحافظ!") # Persian
            break


        if not user_input:
            continue

        if user_input.lower() == "/exit" or user_input.lower() == "/quit":
            print("Bot: خداحافظ!") # Persian
            break
        elif user_input.lower() == "/clear":
            chat_history_list = []
            print("Bot: تاریخچه گفتگو پاک شد.") # Persian
            logger.info("History cleared via /clear command.")
            continue
        elif user_input.lower() == "/model":
            print(f"Bot: Currently using model: {GITHUB_AI_MODEL_NAME_FOR_ENDPOINT}")
            rag_status_msg = "فعال (اطلاعات از چت‌های گذشته بازیابی می‌شود)" if rag_program_available else "غیرفعال" # Persian
            print(f"Bot: وضعیت RAG: {rag_status_msg}") # Persian
            continue
        elif user_input.lower() == "/help":
            print("Bot: دستورات موجود:") # Persian
            print("  /clear - تاریخچه گفتگو را پاک می‌کند.") # Persian
            print("  /model - اطلاعات مدل فعلی و وضعیت RAG را نمایش می‌دهد.") # Persian
            print("  /help  - این پیام راهنما را نمایش می‌دهد.") # Persian
            print("  /exit  - از برنامه خارج می‌شود.") # Persian
            continue


        log_user_message = user_input if len(user_input) < 150 else f"{user_input[:150]}..."
        logger.info(f"Received message: '{log_user_message}'")
        logger.debug(f"History size before adding user message: {len(chat_history_list)}")

        # Process message
        bot_response, retrieved_contexts = process_message(user_input, chat_history_list)

        print(f"Bot: {bot_response}")

        # Log retrieved context if RAG was used and successful
        if retrieved_contexts:
            logger.info(f"For question '{log_user_message}', RAG retrieved {len(retrieved_contexts)} passages:")
            for i, doc_text in enumerate(retrieved_contexts):
                doc_snippet = str(doc_text)[:200] + "..." if len(str(doc_text)) > 200 else str(doc_text)
                logger.info(f"  Retrieved Doc {i+1}: {doc_snippet}")
        elif rag_program_available: # RAG is available but contexts might be empty
             logger.info(f"For question '{log_user_message}', RAG retrieved 0 passages or an issue occurred during retrieval display.")


        # Update History
        chat_history_list.append({"role": "user", "content": user_input})
        if len(chat_history_list) > MAX_HISTORY_LENGTH:
            chat_history_list[:] = chat_history_list[len(chat_history_list) - MAX_HISTORY_LENGTH:]
            logger.debug(f"History truncated (after user): Now {len(chat_history_list)} items")

        if bot_response: # Ensure bot_response is not None before adding to history
            chat_history_list.append({"role": "assistant", "content": bot_response})
            if len(chat_history_list) > MAX_HISTORY_LENGTH:
                chat_history_list[:] = chat_history_list[len(chat_history_list) - MAX_HISTORY_LENGTH:]
                logger.debug(f"History truncated (after assistant): Now {len(chat_history_list)} items")
        
        logger.debug(f"History size after assistant response: {len(chat_history_list)}")


# Main Function to Run the Bot___________________________________________________________________________
def main() -> None:
    logger.info("--- Starting RAG Chat (Terminal Mode) ---")
    logger.info(f"Using LLM for DSPy/Fallback: {GITHUB_AI_MODEL_NAME_FOR_ENDPOINT} via {GITHUB_AI_BASE_URL}")
    logger.info(f"Using Embedding Model: {EMBEDDING_MODEL_NAME}")
    logger.info(f"Chroma DB Path: {CHROMA_DB_PATH}, Collection: {COLLECTION_NAME}")
    logger.info(f"Max History Length (messages): {MAX_HISTORY_LENGTH}")
    logger.info(f"DSPy RAG Status: {'ENABLED' if rag_program_available else 'DISABLED'}")
    if not fallback_github_ai_client:
        logger.warning("Fallback GitHub AI client FAILED to initialize. Fallback functionality will be impaired.")
    if not rag_embedding_model or not rag_chroma_client:
        logger.warning("One or more RAG components (embedding model, Chroma client) failed to initialize. RAG will be disabled.")

    run_terminal_chat() # Start terminal interaction

    logger.info("Application has stopped.")

if __name__ == "__main__":
    main()