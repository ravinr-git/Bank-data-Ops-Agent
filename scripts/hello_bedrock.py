"""Phase 2 smoke test: send one prompt to the configured LLM and print the reply + token usage.

Run from the project root:
    .venv/bin/python scripts/hello_bedrock.py
    LLM_PROVIDER=bedrock .venv/bin/python scripts/hello_bedrock.py   # once Bedrock access is back

(The file keeps the spec's name; it works with either provider via app/llm.py.)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow `python scripts/hello_bedrock.py` from the project root to import `app`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import get_settings  # noqa: E402
from app.llm import LLMConfigError, get_chat_model  # noqa: E402

PROMPT = "In one sentence: what is source-to-target reconciliation in a bank data warehouse?"


def main() -> int:
    settings = get_settings()
    print(f"provider   : {settings.llm_provider}")
    print(f"model      : {settings.model_name}")
    print(f"max_tokens : {settings.max_tokens}")
    print(f"prompt     : {PROMPT}\n")

    try:
        model = get_chat_model(settings)
        started = time.perf_counter()
        response = model.invoke(PROMPT)
        latency_ms = int((time.perf_counter() - started) * 1000)
    except LLMConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - smoke test: show any provider error plainly
        print(f"CALL FAILED ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    # `.text` joins the text blocks only (skips any thinking blocks in the content list).
    print("reply:")
    print(response.text.strip() or "(no text in reply)")

    # usage_metadata is LangChain's provider-neutral token count; same keys for Bedrock and Anthropic.
    usage = response.usage_metadata or {}
    print("\ntoken usage:")
    print(f"  input_tokens  : {usage.get('input_tokens')}")
    print(f"  output_tokens : {usage.get('output_tokens')}")
    print(f"  total_tokens  : {usage.get('total_tokens')}")
    stop = response.response_metadata.get("stop_reason") or response.response_metadata.get("stopReason")
    print(f"  stop_reason   : {stop}")
    print(f"  latency_ms    : {latency_ms}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
