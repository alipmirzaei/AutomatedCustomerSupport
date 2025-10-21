import re
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Pattern, Optional
import pandas as pd

# Configurations________________________________________________________________________________________
DATA_DIR = Path(r"C:/Files/RAG_Project/DB/chat_data")
OUTPUT_EXCEL = Path("anonymized_chat_pairs_staggered.xlsx")
LOG_LEVEL = logging.INFO

# Enable logging________________________________________________________________________________________
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Compile Patterns______________________________________________________________________________________
SKIP_PATTERNS: List[Pattern] = [
    re.compile(r"^(?:chatId|آدرس گفتگو|نام|ip|ایمیل|سیستم عامل|مرورگر|کشور|توضیحات|اولین بازدید|آخرین بازدید|تعداد بازدید|اپراتور پاسخگو)\s*:", re.IGNORECASE),
    re.compile(r"^-+\s+.*?\s+\d+\s+.*? \d{4}\s+-+$"),
    re.compile(r"^\S+\.(?:png|jpe?g|gif|pdf|zip)\s*\|"),
    re.compile(r"^\[.*\(\d{2}:\d{2}\)\s*\]$") # Catches transfers, closures, ratings
]
TURN_PATTERN = re.compile(r"^(.*?)\s*\((\d{2}:\d{2})\):\s*(.*)")

ANON_PATTERNS: Dict[Pattern, str] = {
    re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[A-Za-z]{2,}"): "[EMAIL]",
    re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"): "[IP]",
    re.compile(r"(?:\b09|\+989)\d{9}\b|\b0\d{10}\b"): "[PHONE]",
    re.compile(r"(کد ملی\s*[:\s]*)\d{10}\b"): r"\1[NATIONAL_ID]",
}


def anonymize(text: str) -> str:
    """Replace sensitive info according to compiled patterns."""
    if not isinstance(text, str): # Handle potential non-string data
        return ""
    for pattern, repl in ANON_PATTERNS.items():
        text = pattern.sub(repl, text)
    return text.replace("\u0000", "").strip()

# Helper to first parse all valid turns_________________________________________________________________
def _parse_all_turns(path: Path) -> List[Dict[str, str]]:
    """Parses a file into a list of speaker/text turns, skipping irrelevant lines."""
    turns = []
    current_turn: Optional[Dict[str, str]] = None

    for raw in path.read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or any(p.match(line) for p in SKIP_PATTERNS):
            # Flush previous turn before skipping
            if current_turn:
                turns.append(current_turn)
                current_turn = None
            continue

        m = TURN_PATTERN.match(line)
        if m: # New speaker turn starts
            # Flush previous turn if exists
            if current_turn:
                turns.append(current_turn)

            speaker, _time, msg = m.groups()
            speaker_type = "user" if speaker.lower().startswith("کاربر") else "support"
            current_turn = {
                "speaker_type": speaker_type,
                "text": anonymize(msg) # Anonymize here
            }
        elif current_turn: # Continuation line
            # Check if continuation is just whitespace before adding newline
            anon_line = anonymize(line)
            if anon_line: # Only add if anonymized line has content
                 current_turn["text"] += "\n" + anon_line
        else:
            # Line before the first valid turn - ignore
            logger.debug(f"Skipping initial non-turn line in {path.name}: {line[:50]}...")


    # Add the very last turn if it exists
    if current_turn:
        turns.append(current_turn)

    return turns


# New Function to Parse with Staggered Logic____________________________________________________________
def parse_file_staggered(path: Path) -> List[Tuple[str, str]]:
    """
    Reads a single chat file and returns list of (user_block, support_block) pairs,
    where support_block immediately follows user_block chronologically.
    """
    all_turns = _parse_all_turns(path)
    pairs: List[Tuple[str, str]] = []

    current_user_messages: List[str] = []
    current_support_messages: List[str] = []

    for i, turn in enumerate(all_turns):
        speaker_type = turn["speaker_type"]
        text = turn["text"]

        if not text: continue # Skip turns that became empty after anonymization

        if speaker_type == "user":
            # If we encounter a user message AND there was a preceding support message block,
            # it means the previous exchange ended. We pair the *previous* user block
            # with the *previous* support block *if* both existed.
            if current_support_messages:
                if current_user_messages: # Only pair if there was a user msg block too
                    user_block = "\n".join(current_user_messages)
                    support_block = "\n".join(current_support_messages)
                    pairs.append((user_block, support_block))
                    logger.debug(f"Paired U:[{user_block[:30]}...] with S:[{support_block[:30]}...]")
                else:
                     # Support messages existed but no preceding user message block - orphan support msg
                     logger.debug(f"Discarding orphan support block: [{support_block[:30]}...]")

                # Reset both blocks for the new user message
                current_user_messages = []
                current_support_messages = []

            # Add the current user message to its block
            current_user_messages.append(text)

        elif speaker_type == "support":
            # Add the current support message to its block
            # This might be the first support message after a user block,
            # or a continuation of previous support messages.
            current_support_messages.append(text)

    # After the loop, handle the last potential pair____________________________________________________
    # If we finished with a user block followed by a support block
    if current_user_messages and current_support_messages:
        user_block = "\n".join(current_user_messages)
        support_block = "\n".join(current_support_messages)
        pairs.append((user_block, support_block))
        logger.debug(f"Paired final U:[{user_block[:30]}...] with S:[{support_block[:30]}...]")
    elif current_user_messages:
         logger.debug(f"Discarding final user block with no following support: [{user_block[:30]}...]")
    elif current_support_messages:
         logger.debug(f"Discarding final support block with no preceding user: [{support_block[:30]}...]")


    # No need to filter empty pairs here as pairing logic requires both non-empty
    return pairs


def main():
    all_data = []
    files = sorted(DATA_DIR.glob("*.txt"))
    logger.info(f"Found {len(files)} files in {DATA_DIR}")

    file_count = 0
    total_pairs_extracted = 0
    for f in files:
        if not f.is_file(): continue # Skip directories if any

        file_count += 1
        logger.info(f"Processing file {file_count}/{len(files)}: {f.name}")
        try:
            # ---  parsing function ---
            pairs = parse_file_staggered(f)
            # -------------------------
            logger.debug(f"{f.name}: extracted {len(pairs)} staggered pairs")
            for user_msg_block, support_msg_block in pairs:
                # Ensure blocks are not just whitespace before adding
                if user_msg_block.strip() or support_msg_block.strip():
                     all_data.append({
                         "Source File": f.name,
                         "User Messages": user_msg_block,
                         "Support Messages": support_msg_block
                     })
                     total_pairs_extracted += 1
                else:
                     logger.debug(f"Skipping pair from {f.name} as both blocks were whitespace.")

        except Exception as e:
            # Log file-specific errors but continue processing other files
            logger.error(f"Error parsing {f.name}: {e}", exc_info=True) # Log traceback too

    logger.info(f"Finished processing. Extracted {total_pairs_extracted} pairs from {file_count} files.")

    if all_data:
        df = pd.DataFrame(all_data)
        try:
            df.to_excel(OUTPUT_EXCEL, index=False, engine='openpyxl') # Specify engine
            logger.info(f"Saved {len(df)} rows to {OUTPUT_EXCEL}")
        except Exception as e:
             logger.error(f"Error writing Excel file {OUTPUT_EXCEL}: {e}", exc_info=True)
    else:
        logger.warning("No data extracted to save to Excel.")


if __name__ == "__main__":
    main()