#!/usr/bin/env python3
"""
Clean messy PubMed JSON and summarize valid abstracts using
a locally hosted Llama 3.3 70B model through vLLM.

Usage:
    python summarize_abstracts.py input.json --out results.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from typing import Any, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ---------------- Configuration ----------------

API_URL = "http://192.168.1.100:8000/v1/chat/completions"
MODEL_NAME = "neuralmagic/Llama-3.3-70B-Instruct-quantized.w4a16"

CONNECT_TIMEOUT = 5
READ_TIMEOUT = 90
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("summarize_abstracts")

# ---------------- Clean data model ----------------
@dataclass
class CleanRecord:
    pmid: str
    title: str
    abstract: str
    authors: str

def first_present(
    data: dict,
    keys: list[str],
) -> Optional[Any]:
    """Return the first non-null/non-empty value."""
    for key in keys:
        value = data.get(key)
        if value not in (None, "", []):
            return value
    return None

def normalize_authors(raw: Any) -> str:
    """Convert different author formats into a string."""
    if raw is None:
        return "Unknown"

    if isinstance(raw, list):
        authors = [str(a).strip() for a in raw if a]
        return ", ".join(authors) if authors else "Unknown"

    if isinstance(raw, str):
        return raw.strip() or "Unknown"

    return "Unknown"

def clean_record(raw: Any) -> Optional[CleanRecord]:
    """Validate and normalize one legacy record."""

    if not isinstance(raw, dict):
        log.warning("Skipping non-object record: %r", raw)
        return None

    pmid_value = first_present(raw, ["id", "PMID", "pmid"])
    pmid = str(pmid_value) if pmid_value is not None else "UNKNOWN_ID"

    # Skip known corrupted/error records.
    if (
        isinstance(pmid_value, str)
        and pmid_value.strip().upper().startswith("ERR")
    ):
        log.warning("Skipping corrupted record: %s", pmid)
        return None

    abstract = first_present(
        raw,
        ["abstract_text", "Abstract", "abstract"],
    )

    if not abstract or not str(abstract).strip():
        log.warning("Skipping %s: no usable abstract", pmid)
        return None

    title = first_present(
        raw,
        ["ArticleTitle", "title", "Title"],
    )
    title = str(title).strip() if title else "Untitled"

    authors = normalize_authors(
        first_present(raw, ["authorList", "authors", "Authors"])
    )

    return CleanRecord(
        pmid=pmid,
        title=title,
        abstract=str(abstract).strip(),
        authors=authors,
    )

def load_and_clean(raw_json: str) -> list[CleanRecord]:
    """Parse JSON and return only usable records."""

    data = json.loads(raw_json)

    if not isinstance(data, list):
        data = [data]

    records = []

    for entry in data:
        record = clean_record(entry)
        if record:
            records.append(record)

    log.info(
        "Cleaned %d/%d records",
        len(records),
        len(data),
    )

    return records


# ---------------- LLM payload ----------------
def build_payload(record: CleanRecord) -> dict:
    """Create an OpenAI-compatible vLLM request."""

    return {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a clinical research assistant. "
                    "Respond with exactly one sentence and nothing else."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Summarize the clinical outcome of this study "
                    "in one sentence.\n\n"
                    f"Title: {record.title}\n"
                    f"Abstract: {record.abstract}"
                ),
            },
        ],
        "temperature": 0.2,
        "max_tokens": 150,
    }


# ---------------- HTTP session ----------------

def make_session() -> requests.Session:
    """Retry only transient server errors."""

    session = requests.Session()

    retry = Retry(
        total=3,
        backoff_factor=2,
        status_forcelist=[502, 503, 504],
        allowed_methods=["POST"],
        raise_on_status=False,
    )

    adapter = HTTPAdapter(max_retries=retry)

    session.mount("http://", adapter)
    session.mount("https://", adapter)

    return session
# ---------------- LLM call ----------------
def call_llm(
    session: requests.Session,
    record: CleanRecord,
) -> dict:
    """Send one record and return either a summary or an error."""

    result = {
        "pmid": record.pmid,
        "title": record.title,
        "summary": None,
        "error": None,
    }

    start = time.monotonic()

    try:
        response = session.post(
            API_URL,
            json=build_payload(record),
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )

        response.raise_for_status()

        body = response.json()
        result["summary"] = (
            body["choices"][0]["message"]["content"].strip()
        )

        log.info(
            "%s completed in %.1fs",
            record.pmid,
            time.monotonic() - start,
        )

    except requests.exceptions.ConnectTimeout:
        result["error"] = (
            "connect_timeout: could not reach local server"
        )

    except requests.exceptions.ReadTimeout:
        result["error"] = (
            f"read_timeout: no response within {READ_TIMEOUT}s"
        )

    except requests.exceptions.ConnectionError as exc:
        result["error"] = f"connection_error: {exc}"

    except requests.exceptions.HTTPError as exc:
        result["error"] = f"http_error: {exc}"

    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        result["error"] = f"malformed_response: {exc}"

    except requests.exceptions.RequestException as exc:
        result["error"] = f"request_failed: {exc}"

    if result["error"]:
        log.error("%s: %s", record.pmid, result["error"])

    return result

# ---------------- Main ----------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize PubMed abstracts using local Llama."
    )

    parser.add_argument(
        "input",
        help="Input JSON file, or '-' for stdin.",
    )

    parser.add_argument(
        "--out",
        default="results.json",
        help="Output file.",
    )

    args = parser.parse_args()

    try:
        if args.input == "-":
            raw_json = sys.stdin.read()
        else:
            with open(args.input, "r", encoding="utf-8") as f:
                raw_json = f.read()

        records = load_and_clean(raw_json)

    except (OSError, json.JSONDecodeError) as exc:
        log.error("Could not load input: %s", exc)
        return 1

    if not records:
        log.warning("No usable records found.")
        return 0

    session = make_session()
    # Process sequentially to avoid unnecessary inference concurrency.
    results = [
        call_llm(session, record)
        for record in records
    ]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    successful = sum(
        result["error"] is None
        for result in results
    )

    log.info(
        "Done: %d/%d succeeded. Wrote %s",
        successful,
        len(results),
        args.out,
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())