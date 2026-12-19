"""Shared LiteLLM setup: one Router plus global cost logging and caching.

Both call paths import from here — the raw gateway (src/gateway.py) and the
LangChain model (src/langchain_model.py) — so fallback, routing, cost tracking
and caching apply everywhere, including the agent and the eval judge.
"""
import json
import time

import litellm
from litellm import Router
from litellm.caching import Cache

from src.config import PRIMARY_MODEL, FALLBACK_MODELS

# FR-26: cache identical calls (mind the staleness note in the build guide)
litellm.cache = Cache(type="local")


# FR-25: log EVERY call's cost — the agent, the judge, retries — not just final answers.
# success_callback fires for all litellm calls, including the LangChain ChatLiteLLM ones.
def _log_cost(kwargs, completion_response, start_time, end_time):
    with open("costs.jsonl", "a") as f:
        f.write(json.dumps({
            "t": time.time(),
            "model": kwargs.get("model"),
            "label": (kwargs.get("metadata") or {}).get("label", "chat"),
            "cost": kwargs.get("response_cost", 0),  # litellm computes this for you
        }) + "\n")


litellm.success_callback = [_log_cost]

# FR-24 (fallback) + FR-23a (routing): one Router shared by every path
_model_list = [{"model_name": "scout", "litellm_params": {"model": PRIMARY_MODEL}}]
_model_list += [{"model_name": "scout", "litellm_params": {"model": m}} for m in FALLBACK_MODELS]

router = Router(
    model_list=_model_list,
    routing_strategy="simple-shuffle",  # or "least-busy", "latency-based-routing"
    fallbacks=[{"scout": FALLBACK_MODELS}],
)
