"""One entry point for raw model calls, routed through the shared gateway."""
import litellm
from litellm import completion

from src.llm import router


def chat(messages, model=None, label="chat", **kw):
    """One chat call through the gateway. Returns text + cost + usage.

    `messages` is a list of {"role": "system"|"user"|"assistant", "content": "..."}.
    `label` tags the call so it can be found in costs.jsonl.
    Pass `model` to force a specific model (e.g. a fixed eval judge); this bypasses
    the shared router. Leave it out for normal calls so routing and fallback apply.
    """
    metadata = {"label": label}
    if model:
        resp = completion(model=model, messages=messages, metadata=metadata, **kw)
    else:
        resp = router.completion(model="scout", messages=messages, metadata=metadata, **kw)
    try:
        cost = litellm.completion_cost(completion_response=resp)
    except Exception:
        cost = None  # some providers don't report cost
    return {
        "text": resp.choices[0].message.content,
        "cost": cost,
        "usage": getattr(resp, "usage", None),
        "raw": resp,
    }
