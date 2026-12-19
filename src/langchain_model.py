"""The gateway as a LangChain chat model, so agent calls share the same
routing, fallback, cost logging and caching as the raw gateway.
"""
from src.config import PRIMARY_MODEL
from src.llm import router

try:
    from langchain_litellm import ChatLiteLLMRouter

    def get_chat_model(**kw):
        # Same Router as the raw gateway -> fallback, routing, cost and cache apply here too.
        return ChatLiteLLMRouter(router=router, model_name="scout", **kw)

except ImportError:  # older langchain-litellm without the router wrapper
    from langchain_litellm import ChatLiteLLM

    def get_chat_model(**kw):
        # Global cache + cost callback (src/llm.py) still apply; agent-level fallback is lost.
        return ChatLiteLLM(model=PRIMARY_MODEL, **kw)
