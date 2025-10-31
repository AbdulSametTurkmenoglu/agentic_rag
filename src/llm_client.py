from typing import Optional
from anthropic import Anthropic
from .config import RAGConfig

_client = None


def get_anthropic_client(api_key: str):
    global _client
    if _client is None:
        _client = Anthropic(api_key=api_key)
    return _client


def call_llm(prompt: str, cfg: RAGConfig, max_tokens: int = 512) -> str:
    """
    Anthropic LLM'ine güvenli çağrı yapar.
    """
    client = get_anthropic_client(cfg.ANTHROPIC_API_KEY)

    try:
        resp = client.messages.create(
            model=cfg.LLM_MODEL,
            max_tokens=max_tokens,
            temperature=cfg.TEMPERATURE,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        return resp.content[0].text
    except Exception as e:
        print(f" LLM çağrı hatası: {e}")
        return "[LLM cevap hatası]"