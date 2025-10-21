import logging
import os
import json
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from telegram.helpers import escape_markdown
import dspy
from dspy.retrieve.chromadb_rm import ChromadbRM
from sentence_transformers import SentenceTransformer
import chromadb
import types
from openai import OpenAI


# Configurations________________________________________________________________________________________

# Global Variables
try:
    TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
except KeyError:
    logging.error("FATAL: TELEGRAM_BOT_TOKEN environment variable not set.")
    exit("Please set the TELEGRAM_BOT_TOKEN environment variable.")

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
        # Configure Retrieval Model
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
                show_progress_bar=True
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
        context_list = [doc for doc in retrieved_docs.passages if isinstance(doc, str)]

        # Concatenate for prompt
        context_str = "\n---\n".join(context_list)

        # Call predictor and unpack
        prediction = self.generate_answer(context=context_str, history=history, question=question)

        # Extract answer text (handle potential list/tuple or object)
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
        return "Sorry, the AI model (fallback) is not available at the moment due to an internal error."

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
            return "Sorry, received an unexpected or empty format from the fallback AI."
    except Exception as e: # Catches API errors from openai library
        logger.error(f"Error communicating with GitHub AI API (fallback): {e}", exc_info=True)
        return f"Sorry, an error occurred while communicating with the AI model (fallback)."


# Telegram Bot Handlers__________________________________________________________________________________
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_name_escaped = escape_markdown(update.effective_user.first_name, version=2)
    model_name_escaped = escape_markdown(str(GITHUB_AI_MODEL_NAME_FOR_ENDPOINT), version=2)
    chat_id = update.message.chat_id
    if 'history' in context.chat_data:
        del context.chat_data['history']
        logger.info(f"Cleared history for chat_id {chat_id} on /start")

    rag_status = "enabled" if rag_program_available else "disabled"
    await update.message.reply_text(
        f"Hi {user_name_escaped}\\! I'm your personal bot using model '{model_name_escaped}'\\.\n"
        f"RAG support \\(retrieving info from past chats\\) is currently **{rag_status}**\\.\n"
        f"I can remember the last {MAX_HISTORY_LENGTH // 2} turns of our conversation\\.\n"
        f"Send me a message\\! Use /clear to reset memory, /help for more info\\.",
        parse_mode='MarkdownV2'
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    model_name_escaped = escape_markdown(str(GITHUB_AI_MODEL_NAME_FOR_ENDPOINT), version=2)

    rag_status = "enabled" if rag_program_available else "disabled"
    await update.message.reply_text(
        f"I use the model: {model_name_escaped}\\.\n"
        f"RAG \\(Retrieval\\-Augmented Generation\\) is {rag_status}\\. When enabled, I search relevant past support interactions to answer your questions\\.\n"
        f"I remember the last {MAX_HISTORY_LENGTH // 2} turns of our chat\\.\n\n"
        "Commands:\n"
        "/start \\- Welcome message \\(clears history\\)\n"
        "/help \\- Show this help message\n"
        "/clear \\- Forget the conversation history\n"
        f"/model \\- Show the current model \\({model_name_escaped}\\)",
        parse_mode='MarkdownV2'
    )

async def clear_history(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.message.chat_id
    if 'history' in context.chat_data and context.chat_data['history']:
        del context.chat_data['history']
        logger.info(f"Cleared history for chat_id {chat_id} via /clear.")
        await update.message.reply_text("Okay, I've cleared our previous conversation history.")
    else:
        logger.info(f"No history found to clear for chat_id {chat_id}.")
        await update.message.reply_text("There's no conversation history to clear.")

async def show_model(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(f"Currently using model: `{GITHUB_AI_MODEL_NAME_FOR_ENDPOINT}`", parse_mode='MarkdownV2')


# Main Message Handler using DSPy RAG____________________________________________________________________
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        logger.warning("Received update with no message text.")
        return

    user_message = update.message.text.strip()
    if not user_message:
        logger.info("Received empty message after stripping.")
        return

    chat_id = update.message.chat_id
    # Shorten user_message for logging if it's too long
    log_user_message = user_message if len(user_message) < 150 else f"{user_message[:150]}..."
    logger.info(f"Received message from chat_id {chat_id}: '{log_user_message}'")


    chat_history_list = context.chat_data.setdefault('history', [])
    logger.debug(f"Chat {chat_id} history size before adding user message: {len(chat_history_list)}")

    await context.bot.send_chat_action(chat_id=chat_id, action='typing')

    response_text = None
    if rag_program_available and rag_program:
        try:
            formatted_history_for_dspy = format_history_for_dspy(chat_history_list)
            # Shorten history for logging if it's too long
            log_formatted_history = formatted_history_for_dspy if len(formatted_history_for_dspy) < 150 else f"{formatted_history_for_dspy[:150]}..."
            logger.info(f"Running DSPy RAG for question: '{log_user_message}' with history: '{log_formatted_history}'")
            
            prediction_output = rag_program(question=user_message, history=formatted_history_for_dspy)
            response_text = prediction_output.answer
            
            # Shorten response_text for logging
            log_response_text = response_text if len(response_text) < 150 else f"{response_text[:150]}..."
            logger.info(f"DSPy generated answer for chat {chat_id}: {log_response_text}")

            # --- THIS IS THE KEY CHANGE FOR LOGGING RETRIEVED CONTEXT ---
            if hasattr(prediction_output, 'context') and prediction_output.context:
                logger.info(f"Chat {chat_id}: For question '{log_user_message}', RAG retrieved {len(prediction_output.context)} passages:")
                for i, doc_text in enumerate(prediction_output.context):
                    # Ensure doc_text is a string before slicing, and provide a snippet
                    doc_snippet = str(doc_text)[:200] + "..." if len(str(doc_text)) > 200 else str(doc_text)
                    logger.info(f"  Chat {chat_id} - Retrieved Doc {i+1}: {doc_snippet}")
            elif hasattr(prediction_output, 'context'): # Context attribute exists but is empty/None
                 logger.info(f"Chat {chat_id}: For question '{log_user_message}', RAG retrieved 0 passages.")
            # --- END OF KEY CHANGE ---

        except Exception as e:
            logger.error(f"Error executing DSPy RAG program for chat {chat_id}: {e}", exc_info=True)
            await update.message.reply_text("I encountered an issue with my advanced processing. Trying a simpler approach...")
            response_text = get_github_ai_response(chat_history_list, user_message)
    else:
        logger.warning(f"DSPy RAG not available or not instantiated for chat {chat_id}. Using direct GitHub AI call (no retrieval).")
        response_text = get_github_ai_response(chat_history_list, user_message)

    # Update History and Reply___________________________________________________________________________
    chat_history_list.append({"role": "user", "content": user_message})
    
    if len(chat_history_list) > MAX_HISTORY_LENGTH:
        chat_history_list[:] = chat_history_list[len(chat_history_list) - MAX_HISTORY_LENGTH:]
        logger.debug(f"History truncated (after user) for chat {chat_id}: Now {len(chat_history_list)} items")

    if response_text:
        await update.message.reply_text(response_text)
        chat_history_list.append({"role": "assistant", "content": response_text})
        if len(chat_history_list) > MAX_HISTORY_LENGTH:
             chat_history_list[:] = chat_history_list[len(chat_history_list) - MAX_HISTORY_LENGTH:]
             logger.debug(f"History truncated (after assistant) for chat {chat_id}: Now {len(chat_history_list)} items")
    else:
        await update.message.reply_text("I'm sorry, I couldn't get a response from the model at this time. Please try again later.")

    context.chat_data['history'] = chat_history_list
    logger.debug(f"Chat {chat_id} history size after assistant response: {len(context.chat_data['history'])}")


# Main Function to Run the Bot___________________________________________________________________________
def main() -> None:
    logger.info("--- Starting Telegram Bot ---")
    logger.info(f"Using LLM for DSPy/Fallback: {GITHUB_AI_MODEL_NAME_FOR_ENDPOINT} via {GITHUB_AI_BASE_URL}")
    logger.info(f"Using Embedding Model: {EMBEDDING_MODEL_NAME}")
    logger.info(f"Chroma DB Path: {CHROMA_DB_PATH}, Collection: {COLLECTION_NAME}")
    logger.info(f"Max History Length (messages): {MAX_HISTORY_LENGTH}")
    logger.info(f"DSPy RAG Status: {'ENABLED' if rag_program_available else 'DISABLED'}")
    if not fallback_github_ai_client:
        logger.warning("Fallback GitHub AI client FAILED to initialize. Fallback functionality will be impaired.")
    if not rag_embedding_model or not rag_chroma_client:
        logger.warning("One or more RAG components (embedding model, Chroma client) failed to initialize. RAG will be disabled.")


    application = (
        Application.builder()
                   .token(TELEGRAM_BOT_TOKEN)
                   .read_timeout(30)
                   .write_timeout(30)
                   .connect_timeout(30)
                   .build()
    )

    # Register command handlers
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("clear", clear_history))
    application.add_handler(CommandHandler("model", show_model))

    # Register message handler for non-command text messages
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Start the Bot
    logger.info("Bot starting polling...")
    try:
        application.run_polling(allowed_updates=Update.ALL_TYPES)
    except Exception as e:
        logger.critical(f"Bot polling failed critically: {e}", exc_info=True)
    finally:
        logger.info("Bot has stopped.")

if __name__ == "__main__":
    main()