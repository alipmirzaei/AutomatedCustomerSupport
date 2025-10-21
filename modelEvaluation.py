import os
import json
import pandas as pd
from datasets import Dataset
import logging

from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
    answer_correctness,
    answer_similarity
)
from langchain_openai import ChatOpenAI
# Import Langchain's concrete HuggingFaceEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings as LangchainHuggingFaceEmbeddings


# --- Your Bot's Configurations (for Ragas LLM & Embeddings) ---
try:
    GITHUB_TOKEN = os.environ["GITHUB_TOKEN"]
except KeyError:
    logging.error("FATAL: GITHUB_TOKEN environment variable not set for Ragas LLM.")
    exit("Please set the GITHUB_TOKEN environment variable.")

RAGAS_JUDGE_MODEL_NAME = os.getenv("GITHUB_AI_MODEL_NAME_FOR_ENDPOINT", "openai/gpt-4.1-mini")
RAGAS_JUDGE_BASE_URL = os.getenv("GITHUB_AI_BASE_URL", "https://models.github.ai/inference")
LLM_TEMPERATURE_RAGAS = float(os.getenv("LLM_TEMPERATURE", 0.0)) # For judging, 0.0 is often preferred
LLM_MAX_TOKENS_RAGAS = int(os.getenv("LLM_MAX_TOKENS", 1024))
REQUEST_TIMEOUT_RAGAS = int(os.getenv("REQUEST_TIMEOUT", 1200))

RAGAS_EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "paraphrase-multilingual-mpnet-base-v2")

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def load_evaluation_data(json_filepath):
    try:
        with open(json_filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # Ensure 'contexts' is always a list of strings
        for item in data:
            if "contexts" not in item or not isinstance(item["contexts"], list):
                item["contexts"] = []
            item["contexts"] = [str(c) for c in item["contexts"]] # Ensure all context items are strings

        dataset_dict = {
            "question": [item.get("question") for item in data],
            "answer": [item.get("answer") for item in data],
            "contexts": [item.get("contexts", []) for item in data],
            "ground_truth": [item.get("ground_truth") for item in data]
        }
        hf_dataset = Dataset.from_dict(dataset_dict)
        logger.info(f"Data successfully loaded from {json_filepath}. Number of samples: {len(hf_dataset)}")
        return hf_dataset
    except FileNotFoundError:
        logger.error(f"File {json_filepath} not found.")
        return None
    except json.JSONDecodeError:
        logger.error(f"Error reading JSON file {json_filepath}.")
        return None
    except Exception as e:
        logger.error(f"Unexpected error loading {json_filepath}: {e}")
        return None

def main_evaluation(data_filepath):
    logger.info("--- Starting RAG Evaluation with Ragas ---")

    eval_dataset = load_evaluation_data(data_filepath)
    if eval_dataset is None:
        return

    logger.info(f"Attempting to configure Ragas judging LLM with GitHub AI endpoint.")
    logger.info(f"Model: {RAGAS_JUDGE_MODEL_NAME}, Base URL: {RAGAS_JUDGE_BASE_URL}")

    # Configure LLM for Ragas
    github_llm_for_ragas = None
    try:
        github_llm_for_ragas = ChatOpenAI(
            model=RAGAS_JUDGE_MODEL_NAME,
            api_key=GITHUB_TOKEN,
            base_url=RAGAS_JUDGE_BASE_URL,
            temperature=LLM_TEMPERATURE_RAGAS,
            max_tokens=LLM_MAX_TOKENS_RAGAS,
            request_timeout=REQUEST_TIMEOUT_RAGAS
        )
        logger.info("ChatOpenAI instance configured for Ragas using GitHub AI parameters.")
    except Exception as e:
        logger.error(f"Failed to initialize ChatOpenAI for Ragas with GitHub AI: {e}")
        logger.warning("Ragas evaluation will likely fail if the primary LLM could not be configured and OPENAI_API_KEY is not set.")
        print("********************************************************************************")
        print("WARNING: Configuration of LLM for Ragas using GitHub AI failed.")
        print("Ragas evaluation will likely fail if OPENAI_API_KEY is also not set.")
        print("********************************************************************************")

    # Configure Embeddings for Ragas using Langchain's HuggingFaceEmbeddings
    langchain_embeddings = None
    try:
        langchain_embeddings = LangchainHuggingFaceEmbeddings(model_name=RAGAS_EMBEDDING_MODEL_NAME)
        logger.info(f"Langchain HuggingFaceEmbeddings configured with: {RAGAS_EMBEDDING_MODEL_NAME}.")
    except Exception as e:
        logger.error(f"Failed to initialize Langchain HuggingFaceEmbeddings with {RAGAS_EMBEDDING_MODEL_NAME}: {e}")
        logger.warning("Ragas might fail for embedding-based metrics like answer_similarity or answer_relevancy.")


    metrics_to_evaluate = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        answer_correctness,
        answer_similarity
    ]

    logger.info(f"LLM for Ragas judgments (attempted): {RAGAS_JUDGE_MODEL_NAME} from {RAGAS_JUDGE_BASE_URL}")
    logger.info(f"Embedding Model for Ragas metrics: {RAGAS_EMBEDDING_MODEL_NAME}")
    logger.info(f"Metrics to evaluate: {[m.name for m in metrics_to_evaluate]}")

    logger.info("\nRunning evaluation... This might take some time.")

    evaluation_args = {
        "dataset": eval_dataset,
        "metrics": metrics_to_evaluate,
        "raise_exceptions": False
    }

    if github_llm_for_ragas:
        evaluation_args["llm"] = github_llm_for_ragas
    else:
        logger.error("Primary LLM for Ragas (github_llm_for_ragas) is not configured.")
        if not os.getenv("OPENAI_API_KEY"):
            logger.critical("CRITICAL: No LLM available for Ragas. GitHub AI setup failed and OPENAI_API_KEY is not set.")
            print("CRITICAL ERROR: No LLM is available for Ragas. Evaluation cannot proceed.")
            return

    if langchain_embeddings:
        evaluation_args["embeddings"] = langchain_embeddings
    else:
        logger.warning("Langchain embeddings (langchain_embeddings) is not configured. Metrics requiring embeddings might fail or use Ragas defaults.")


    try:
        result = evaluate(**evaluation_args)
        logger.info("Evaluation completed successfully.")
    except Exception as e:
        logger.error(f"Error during Ragas evaluation: {e}", exc_info=True)
        print(f"Error during Ragas evaluation: {e}")
        print("Possible reasons:")
        print("- Ensure GITHUB_TOKEN and GITHUB_AI_BASE_URL are correctly set.")
        print(f"- The specified LLM ('{RAGAS_JUDGE_MODEL_NAME}') might not be available at the GitHub AI endpoint.")
        print("- ChatOpenAI might not be compatible with your GITHUB_TOKEN format for this endpoint.")
        print("- For more details, set raise_exceptions=True in the evaluate function.")
        return

    print("\n--- Evaluation Results ---")
    if result:
        df_results = result.to_pandas()
        print(df_results)

        print("\n--- Summary (Mean Scores) ---")
        for metric_name in df_results.columns:
            if metric_name not in ["question", "answer", "contexts", "ground_truth"]:
                if pd.api.types.is_numeric_dtype(df_results[metric_name]):
                    mean_score = df_results[metric_name].mean()
                    print(f"{metric_name}: {mean_score:.4f}")
                else:
                    print(f"{metric_name}: (non-numeric data, cannot calculate mean)")

        print("\nScore Interpretation:")
        print("- faithfulness: How factual is the answer based on contexts? (Higher is better, 0-1).")
        print("- answer_relevancy: How relevant is the answer to the question? (Higher is better, 0-1).")
        print("- context_precision: Are the retrieved contexts relevant to the question? (Higher is better, 0-1).")
        print("- context_recall: Were all necessary contexts retrieved to answer the question? (Higher is better, 0-1).")
        print("- answer_correctness: How correct is the answer compared to the ground_truth? (Higher is better, 0-1).")
        print("- answer_similarity: How semantically similar is the answer to the ground_truth? (Higher is better, 0-1).")
    else:
        print("No results to display.")

    logger.info("\n--- Evaluation Finished ---")

if __name__ == "__main__":
    import argparse as main_argparse
    parser = main_argparse.ArgumentParser(description="Evaluate a RAG system using Ragas.")
    parser.add_argument(
        "eval_file_path",
        type=str,
        help="Path to the JSON file containing questions, answers, contexts, and ground truths.",
    )
    args = parser.parse_args()

    main_evaluation(args.eval_file_path)