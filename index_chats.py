import pandas as pd
from sentence_transformers import SentenceTransformer
import chromadb
import logging
import uuid
import os
import sys

# Configurations________________________________________________________________________________________
EXCEL_FILE_PATH    = os.getenv("EXCEL_FILE_PATH", "anonymized_chat_pairs.xlsx")
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "paraphrase-multilingual-mpnet-base-v2"
)
CHROMA_DB_PATH     = os.getenv("CHROMA_DB_PATH", "./chroma_db_chat")
COLLECTION_NAME    = os.getenv("COLLECTION_NAME", "chat_support")
BATCH_SIZE         = int(os.getenv("CHROMA_BATCH_SIZE", "5000"))

# Enable logging________________________________________________________________________________________
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Expected Column Names (Case-Sensitive)________________________________________________________________
USER_COL = "User Messages"
SUPPORT_COL = "Support Messages"
SOURCE_COL = "Source File"

def create_or_get_collection(client):
    """Gets or creates the ChromaDB collection."""
    try:
        logging.info(f"Attempting to get or create collection: '{COLLECTION_NAME}'")
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"embedding_model": EMBEDDING_MODEL_NAME}
        )
        current_count = collection.count() # Get count after ensuring collection exists
        logging.info(f"Collection '{COLLECTION_NAME}' ready. Currently contains {current_count} items.")
        return collection, current_count # Return count for potential reuse
    except Exception as e:
        logging.error(f"Error creating/getting collection '{COLLECTION_NAME}': {e}", exc_info=True)
        sys.exit(1)

def prepare_and_index_data(collection, model):
    """
    Reads Excel, pairs User[i] with Support[i+1], embeds, and indexes in batches.
    """
    if not os.path.exists(EXCEL_FILE_PATH):
        logging.error(f"Excel file not found at: {EXCEL_FILE_PATH}")
        return

    try:
        df = pd.read_excel(EXCEL_FILE_PATH)
        logging.info(f"Loaded {len(df)} rows from Excel.")
    except Exception as e:
        logging.error(f"Failed to read Excel: {e}", exc_info=True)
        return

    # --- Verify Column Names ---
    actual_columns = list(df.columns)
    logging.info(f"Actual columns found in Excel: {actual_columns}")
    if USER_COL not in actual_columns or SUPPORT_COL not in actual_columns:
        logging.error(f"Missing required columns! Expected '{USER_COL}' and '{SUPPORT_COL}'. Found: {actual_columns}")
        return
    if SOURCE_COL not in actual_columns:
        logging.warning(f"Optional column '{SOURCE_COL}' not found. Source file metadata will be 'N/A'.")

    df.fillna("", inplace=True) # Handle empty cells

    documents, metadatas, ids = [], [], []
    processed_pairs = 0
    skipped_user_empty = 0
    skipped_support_empty = 0
    logging.info("Starting row processing (pairing User[i] with Support[i+1])...")

    # Iterate up to the second-to-last row to allow looking ahead_______________________________________
    # Use df.iloc for reliable integer-based indexing
    num_rows = len(df)
    for i in range(num_rows - 1): # Stop one row early

        # Get user message from the CURRENT row (i)
        user_msg = str(df.iloc[i].get(USER_COL, "")).strip()

        # Get support message from the NEXT row (i+1)
        support_msg = str(df.iloc[i + 1].get(SUPPORT_COL, "")).strip()

        # Get source file from the CURRENT row
        source_file = str(df.iloc[i].get(SOURCE_COL, "N/A"))

        # --- Create combined document ONLY if user[i] AND support[i+1] have content ---
        if user_msg and support_msg:
            combined = f"User Query:\n{user_msg}\n\nSupport Response:\n{support_msg}".strip()

            # Ensure combined text is not empty (shouldn't be if both parts exist)
            if combined:
                documents.append(combined)
                # Metadata references the USER'S row index (i)
                metadatas.append({"source_file": source_file, "user_row_index": i})
                # Generate ID based on user's row index (i)
                ids.append(f"pair_{source_file}_{i}_{uuid.uuid4().hex[:8]}")
                processed_pairs += 1
            else:
                 # This case is highly unlikely if user_msg and support_msg are truthy
                 logging.debug(f"Skipping index {i}: Combined text was empty unexpectedly.")

        elif not user_msg:
            skipped_user_empty += 1
            logging.debug(f"Skipping index {i}: User message at row {i} is empty.")
        else: # user_msg exists, but support_msg[i+1] is empty
            skipped_support_empty += 1
            logging.debug(f"Skipping index {i}: Support message at next row {i+1} is empty.")

        if processed_pairs > 0 and processed_pairs % 1000 == 0: # Log progress
            logging.info(f"Prepared {processed_pairs} valid pairs so far...")

    logging.info(f"Finished row processing. Prepared {processed_pairs} valid User[i]/Support[i+1] pairs.")
    logging.info(f"Skipped {skipped_user_empty} rows due to empty user message.")
    logging.info(f"Skipped {skipped_support_empty} potential pairs due to empty support message in next row.")

    total_to_index = len(documents)
    logging.info(f"Total documents to embed and index: {total_to_index}")
    if total_to_index == 0:
        logging.warning("No valid pairs found to index based on the User[i]/Support[i+1] logic. Exiting.")
        return

    # Generate Embeddings_______________________________________________________________________________
    logging.info(f"Generating embeddings for {total_to_index} documents...")
    try:
        # Pass the list of combined documents directly
        embeddings = model.encode(documents, show_progress_bar=True).tolist()
        logging.info("Embeddings generated successfully.")
    except Exception as e:
        logging.error(f"Embedding generation failed: {e}", exc_info=True)
        return

    # Sanity check list lengths
    if not (len(embeddings) == total_to_index == len(metadatas) == len(ids)):
        logging.error(f"Data length mismatch after processing! Docs={total_to_index}, Embeds={len(embeddings)}, Meta={len(metadatas)}, IDs={len(ids)}. Aborting.")
        return

    # Batch-add to ChromaDB_____________________________________________________________________________
    logging.info(f"Adding documents to ChromaDB in batches of {BATCH_SIZE}...")
    items_added_in_run = 0
    for start in range(0, total_to_index, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total_to_index)
        batch_docs      = documents[start:end]
        batch_embeds    = embeddings[start:end]
        batch_meta      = metadatas[start:end]
        batch_ids       = ids[start:end]
        batch_len       = len(batch_ids) # Actual length of this batch

        if batch_len == 0: continue # safety check

        try:
            # Use upsert for robustness if re-running might happen, otherwise add is fine
            collection.upsert( # Changed to upsert
                documents=batch_docs,
                embeddings=batch_embeds,
                metadatas=batch_meta,
                ids=batch_ids
            )
            items_added_in_run += batch_len
            logging.info(f"  • Batch {start//BATCH_SIZE + 1}: Indexed items {start+1}-{end} ({batch_len} items).")
        except Exception as e:
            logging.error(f"Failed to add/upsert batch starting at index {start}: {e}", exc_info=True)
            # Optionally decide whether to continue or stop on batch failure

    logging.info(f"Indexing complete. Added/updated {items_added_in_run} items in this run.")
    logging.info(f"Collection now contains {collection.count()} items.")


if __name__ == "__main__":
    logging.info("--- Starting Chat Data Indexing Script (Staggered Row Pairing Logic) ---")

    # 1. Load embedding model
    model = None
    try:
        logging.info(f"Loading embedding model: {EMBEDDING_MODEL_NAME}")
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        logging.info("SentenceTransformer model loaded.")
    except Exception as e:
        logging.error(f"Failed to load model '{EMBEDDING_MODEL_NAME}': {e}", exc_info=True)
        sys.exit(1)

    # 2. Init ChromaDB client and collection
    collection = None
    try:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        # --- Optional: Clear collection before run ---
        # logging.warning(f"Attempting to DELETE existing collection '{COLLECTION_NAME}' for a fresh start...")
        # try:
        #     client.delete_collection(name=COLLECTION_NAME)
        #     logging.info(f"Collection '{COLLECTION_NAME}' deleted successfully.")
        # except Exception as del_e:
        #     logging.info(f"Could not delete collection (may not exist): {del_e}")
        # --------------------------------------------
        collection, initial_count = create_or_get_collection(client) # Get initial count too
    except Exception as e:
        logging.error(f"ChromaDB client/collection setup failed: {e}", exc_info=True)
        sys.exit(1)

    # 3. Prepare, embed, and batch-index if setup succeeded
    if collection and model:
        prepare_and_index_data(collection, model)
    else:
        logging.error("Cannot proceed without both model and collection.")

    logging.info("--- Indexing Script Finished ---")