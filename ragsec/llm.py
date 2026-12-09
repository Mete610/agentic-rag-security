"""LLM protocol and the vLLM (OpenAI-compatible) client."""
from __future__ import annotations

from typing import Protocol

from ragsec.config import LLM_ID, VLLM_URL


class LLM(Protocol):
    def chat(self, system: str, user: str, max_new_tokens: int,
             thinking: bool = False, json_mode: bool = False) -> str: ...


class VLLMClient:
    def __init__(self, base_url: str = VLLM_URL, model: str = LLM_ID):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=120)
        self.model = model

    def chat(self, system: str, user: str, max_new_tokens: int,
             thinking: bool = False, json_mode: bool = False) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": user})
        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
            max_tokens=max_new_tokens,
            seed=42,
            extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
            **kwargs,
        )
        return (resp.choices[0].message.content or "").strip()
