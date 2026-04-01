"""
ChatWrapper — a transparent factory that returns either a ChatOpenAI or ChatAnthropic
instance depending on the base_url, keeping a single consistent interface across the codebase.

Detection logic:
  - base_url contains "anthropic.com"  → ChatAnthropic  (direct Anthropic API)
  - anything else                       → ChatOpenAI    (OpenAI / OpenRouter / any OAI-compatible endpoint)

Usage (drop-in replacement for ChatOpenAI):
    from ai_benchmark.utils.chatwrapper import ChatWrapper

    model = ChatWrapper(
        model="anthropic/claude-sonnet-4-5",
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or-...",
        temperature=0.0,
    )
"""

from __future__ import annotations

from typing import Optional


def ChatWrapper(
    model: str,
    temperature: float = 0.0,
    base_url: str = "https://openrouter.ai/api/v1",
    api_key: Optional[str] = None,
    max_retries: int = 3,
    max_tokens: int = 5000,
    **kwargs,
):
    """
    Factory that returns a ChatAnthropic or ChatOpenAI instance.

    Args:
        model:       Model identifier (e.g. "anthropic/claude-sonnet-4-5" or
                     "claude-sonnet-4-5" for direct Anthropic).
        temperature: Sampling temperature.
        base_url:    API endpoint. If it contains "anthropic.com" the direct
                     Anthropic SDK is used; otherwise an OAI-compatible client.
        api_key:     Auth key. Falls back to env vars inside each client.
        max_retries: Retry attempts on transient errors.
        max_tokens:  Maximum tokens for the response.
        **kwargs:    Any extra keyword args forwarded to the underlying client.
    """
    if "anthropic.com" in (base_url or ""):
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            temperature=temperature,
            api_key=api_key,
            max_retries=max_retries,
            max_tokens=max_tokens,
            timeout=240,
            **kwargs,
        )
    else:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url=base_url,
            api_key=api_key,
            max_retries=max_retries,
            max_tokens=max_tokens,
            **kwargs,
        )
