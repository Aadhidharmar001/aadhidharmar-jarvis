from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.core.config import Settings
from app.core.exceptions import LLMProviderError


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: List[LLMToolCall] = field(default_factory=list)
    mode: str = "text"  # "text" | "native_tool_call" | "structured_json"
    tokens_estimated: int = 0
    tokens_actual: Optional[int] = None


def _safe_parse_args(raw_args: Any) -> Dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {"_raw_malformed": text}
    return {}


def _sanitize_schema_for_gemini(schema: Any) -> Any:
    """Strip JSON-schema keys unsupported by Gemini functionDeclarations."""
    if isinstance(schema, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in schema.items():
            if k in {"$schema", "title", "additionalProperties", "default"}:
                continue
            cleaned[k] = _sanitize_schema_for_gemini(v)
        return cleaned
    if isinstance(schema, list):
        return [_sanitize_schema_for_gemini(item) for item in schema]
    return schema


def _estimate_tokens(messages: List[Dict[str, str]], reply_text: str) -> int:
    total_chars = sum(len(str(m.get("content", ""))) for m in messages) + len(reply_text or "")
    return max(1, total_chars // 4)


class LLMProvider(ABC):
    """Abstract base class for configurable LLM providers."""

    provider_name: str
    model_name: str
    supports_native_tools: bool = False

    @abstractmethod
    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> str:
        """Generate a completion from chat messages."""

    async def generate_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        """
        Default tool-aware generation that delegates to `generate()`.
        Subclasses override this to use native provider tool-calling & structured JSON schemas.
        """
        text = await self.generate(messages, temperature=temperature)
        return LLMResponse(
            content=text,
            tool_calls=[],
            mode="text",
            tokens_estimated=_estimate_tokens(messages, text),
        )

    @abstractmethod
    async def check_health(self) -> Tuple[bool, str]:
        """Return (is_reachable, human_readable_detail)."""


class OllamaProvider(LLMProvider):
    """Local Ollama provider (free, offline-capable, native tool calling)."""

    supports_native_tools: bool = True

    def __init__(self, base_url: str, model_name: str, timeout: int = 120) -> None:
        self.provider_name = "ollama"
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout

    async def _post_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}/api/chat"
        client_timeout = httpx.Timeout(
            connect=10.0,
            read=float(self.timeout),
            write=30.0,
            pool=10.0,
        )
        try:
            async with httpx.AsyncClient(timeout=client_timeout) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                return resp.json()
        except httpx.ConnectError as exc:
            raise LLMProviderError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Install/start Ollama (`ollama serve`) or switch provider in Settings."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMProviderError(
                f"Ollama timed out after {self.timeout}s waiting for '{self.model_name}'. "
                "If loading the model for the first time, please retry."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(
                f"Ollama error ({exc.response.status_code}): {exc.response.text[:300]}"
            ) from exc
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(
                f"Ollama request failed ({type(exc).__name__}): {exc}"
            ) from exc

    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> str:
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": {"temperature": temperature},
        }
        data = await self._post_chat(payload)
        content = data.get("message", {}).get("content", "")
        if not content:
            raise LLMProviderError("Ollama returned an empty response.")
        return content

    async def generate_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        options: Dict[str, Any] = {"temperature": temperature}
        if tools or json_schema:
            options["num_ctx"] = 8192
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": options,
        }
        if tools:
            payload["tools"] = tools
        elif json_schema:
            payload["format"] = json_schema

        try:
            data = await self._post_chat(payload)
        except LLMProviderError as exc:
            # Graceful fallback if a particular local Ollama model lacks native tool support
            if tools and "does not support tools" in str(exc).lower():
                fallback_text = await self.generate(messages, temperature=temperature)
                return LLMResponse(
                    content=fallback_text,
                    tool_calls=[],
                    mode="text",
                    tokens_estimated=_estimate_tokens(messages, fallback_text),
                )
            raise

        msg = data.get("message", {}) or {}
        raw_calls = msg.get("tool_calls") or []
        parsed_calls: List[LLMToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            parsed_calls.append(
                LLMToolCall(
                    id=str(tc.get("id") or f"call_{idx}_{uuid.uuid4().hex[:8]}"),
                    name=name,
                    arguments=_safe_parse_args(fn.get("arguments")),
                )
            )

        content = str(msg.get("content") or "")
        if not content and not parsed_calls:
            raise LLMProviderError("Ollama returned an empty response.")

        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        actual_tokens = (prompt_tokens + completion_tokens) if (prompt_tokens + completion_tokens) > 0 else None

        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            mode="native_tool_call"
            if parsed_calls
            else ("structured_json" if json_schema else "text"),
            tokens_estimated=actual_tokens or _estimate_tokens(messages, content),
            tokens_actual=actual_tokens,
        )

    async def check_health(self) -> Tuple[bool, str]:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                if self.model_name in models or any(
                    m.startswith(f"{self.model_name}:") for m in models
                ):
                    return True, f"Ollama online ({len(models)} local models)"
                return True, (
                    f"Ollama online, but model '{self.model_name}' not pulled yet "
                    f"(run: ollama pull {self.model_name})"
                )
        except Exception:
            return False, f"Ollama not reachable at {self.base_url}"


class GeminiProvider(LLMProvider):
    """Google Gemini API provider (supports native function calling & structured output)."""

    supports_native_tools: bool = True

    def __init__(self, api_key: str, model_name: str, timeout: int = 120) -> None:
        self.provider_name = "gemini"
        self.api_key = api_key.strip()
        self.model_name = model_name
        self.timeout = timeout

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        tools: Optional[List[Dict[str, Any]]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        contents = []
        for m in messages:
            if m["role"] == "system":
                continue
            role = "model" if m["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})

        gen_cfg: Dict[str, Any] = {"temperature": temperature}
        if json_schema and not tools:
            gen_cfg["responseMimeType"] = "application/json"

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        if tools:
            fn_decls = []
            for t in tools:
                fn = t.get("function", {})
                fn_decls.append(
                    {
                        "name": fn.get("name"),
                        "description": fn.get("description", ""),
                        "parameters": _sanitize_schema_for_gemini(
                            fn.get("parameters", {"type": "object", "properties": {}})
                        ),
                    }
                )
            payload["tools"] = [{"functionDeclarations": fn_decls}]
        return payload

    async def _post_generate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key:
            raise LLMProviderError(
                "GEMINI_API_KEY is not configured. Add it to .env or switch to Ollama."
            )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    url, params={"key": self.api_key}, json=payload
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.TimeoutException as exc:
            raise LLMProviderError(
                f"Gemini request timed out after {self.timeout}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(
                f"Gemini API error ({exc.response.status_code}): {exc.response.text[:300]}"
            ) from exc
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(
                f"Gemini request failed ({type(exc).__name__}): {exc}"
            ) from exc

    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> str:
        data = await self._post_generate(self._build_payload(messages, temperature))
        candidates = data.get("candidates", [])
        if not candidates:
            raise LLMProviderError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            raise LLMProviderError("Gemini returned empty text.")
        return text

    async def generate_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        data = await self._post_generate(
            self._build_payload(messages, temperature, tools=tools, json_schema=json_schema)
        )
        candidates = data.get("candidates", [])
        if not candidates:
            raise LLMProviderError("Gemini returned no candidates.")
        parts = candidates[0].get("content", {}).get("parts", [])

        parsed_calls: List[LLMToolCall] = []
        text_parts: List[str] = []
        for idx, p in enumerate(parts):
            if "functionCall" in p:
                fc = p["functionCall"] or {}
                name = str(fc.get("name") or "").strip()
                if name:
                    parsed_calls.append(
                        LLMToolCall(
                            id=f"gemini_{idx}_{uuid.uuid4().hex[:8]}",
                            name=name,
                            arguments=_safe_parse_args(fc.get("args")),
                        )
                    )
            elif "text" in p:
                text_parts.append(str(p["text"]))

        content = "".join(text_parts).strip()
        if not content and not parsed_calls:
            raise LLMProviderError("Gemini returned empty response.")

        usage_meta = data.get("usageMetadata") or {}
        total_tok = int(
            usage_meta.get("totalTokenCount")
            or (int(usage_meta.get("promptTokenCount") or 0) + int(usage_meta.get("candidatesTokenCount") or 0))
        )
        actual_tokens = total_tok if total_tok > 0 else None

        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            mode="native_tool_call"
            if parsed_calls
            else ("structured_json" if json_schema else "text"),
            tokens_estimated=actual_tokens or _estimate_tokens(messages, content),
            tokens_actual=actual_tokens,
        )

    async def check_health(self) -> Tuple[bool, str]:
        if not self.api_key:
            return False, "GEMINI_API_KEY is not set"
        return True, f"Gemini API key configured ({self.model_name})"


class OpenAIProvider(LLMProvider):
    """OpenAI API provider (supports native tool calling & JSON mode)."""

    supports_native_tools: bool = True

    def __init__(self, api_key: str, model_name: str, timeout: int = 120) -> None:
        self.provider_name = "openai"
        self.api_key = api_key.strip()
        self.model_name = model_name
        self.timeout = timeout

    async def _post_chat(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key:
            raise LLMProviderError(
                "OPENAI_API_KEY is not configured. Add it to .env or switch provider."
            )
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json()
        except httpx.TimeoutException as exc:
            raise LLMProviderError(
                f"OpenAI request timed out after {self.timeout}s."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(
                f"OpenAI API error ({exc.response.status_code}): {exc.response.text[:300]}"
            ) from exc
        except LLMProviderError:
            raise
        except Exception as exc:
            raise LLMProviderError(
                f"OpenAI request failed ({type(exc).__name__}): {exc}"
            ) from exc

    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> str:
        data = await self._post_chat(
            {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
            }
        )
        return str(data["choices"][0]["message"].get("content") or "")

    async def generate_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.2,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> LLMResponse:
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        elif json_schema:
            payload["response_format"] = {"type": "json_object"}

        data = await self._post_chat(payload)
        msg = data["choices"][0]["message"]
        raw_calls = msg.get("tool_calls") or []
        parsed_calls: List[LLMToolCall] = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            parsed_calls.append(
                LLMToolCall(
                    id=str(tc.get("id") or f"openai_{idx}_{uuid.uuid4().hex[:8]}"),
                    name=name,
                    arguments=_safe_parse_args(fn.get("arguments")),
                )
            )
        content = str(msg.get("content") or "")
        usage = data.get("usage") or {}
        total_tok = int(
            usage.get("total_tokens")
            or (int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0))
        )
        actual_tokens = total_tok if total_tok > 0 else None
        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            mode="native_tool_call"
            if parsed_calls
            else ("structured_json" if json_schema else "text"),
            tokens_estimated=actual_tokens or _estimate_tokens(messages, content),
            tokens_actual=actual_tokens,
        )

    async def check_health(self) -> Tuple[bool, str]:
        if not self.api_key:
            return False, "OPENAI_API_KEY is not set"
        return True, f"OpenAI API key configured ({self.model_name})"


def build_llm_provider(
    settings: Settings,
    provider_override: str | None = None,
    model_override: str | None = None,
) -> LLMProvider:
    """Factory that constructs the active LLMProvider from settings/overrides."""
    provider = (provider_override or settings.llm_provider).lower().strip()
    timeout = settings.llm_timeout_seconds

    if provider == "ollama":
        model = model_override or settings.llm_model
        return OllamaProvider(settings.ollama_base_url, model, timeout=timeout)
    if provider == "gemini":
        model = model_override or settings.gemini_model
        return GeminiProvider(settings.gemini_api_key, model, timeout=timeout)
    if provider == "openai":
        model = model_override or settings.openai_model
        return OpenAIProvider(settings.openai_api_key, model, timeout=timeout)

    raise LLMProviderError(f"Unsupported LLM provider: {provider}")
