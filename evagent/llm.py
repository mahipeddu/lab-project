"""LLM backends with one interface: ``chat(messages, tools) -> LLMResponse``.

* ``OpenAICompatBackend`` talks to any OpenAI-compatible server (Ollama,
  llama.cpp ``llama-server``, vLLM, LM Studio). This is the recommended way to
  run gpt-oss-20b on a 16 GB GPU. Standard library only (urllib).
* ``TransformersBackend`` runs a Hugging Face chat model in-process. It parses
  the ``<tool_call>{...}</tool_call>`` format used by Qwen3 / Qwen3.5 models.

Use :func:`make_backend` with a spec string::

    openai:http://localhost:11434/v1|gpt-oss:20b        # Ollama
    openai:http://localhost:8080/v1|gpt-oss-20b         # llama-server
    transformers:Qwen/Qwen3-4B-Instruct-2507
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field


@dataclass
class LLMResponse:
    content: str
    tool_calls: list                      # [{"id", "name", "arguments": dict | str}]
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    raw: dict = field(default_factory=dict)


class OpenAICompatBackend:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, temperature: float = 0.0,
                 seed: int | None = 0, max_tokens: int = 2048, timeout: float = 600, extra: dict | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "none")
        self.temperature, self.seed, self.max_tokens, self.timeout = temperature, seed, max_tokens, timeout
        self.extra = extra or {}
        self.name = model

    def chat(self, messages: list, tools: list | None = None) -> LLMResponse:
        body = {"model": self.model, "messages": _to_openai(messages), "temperature": self.temperature,
                "max_tokens": self.max_tokens, **self.extra}
        if self.seed is not None:
            body["seed"] = self.seed
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        dt = time.perf_counter() - t0
        msg = data["choices"][0]["message"]
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            calls.append({"id": tc.get("id") or f"call_{i}", "name": fn.get("name"), "arguments": _loads(fn.get("arguments"))})
        usage = data.get("usage") or {}
        return LLMResponse(msg.get("content") or "", calls, int(usage.get("prompt_tokens", 0)),
                           int(usage.get("completion_tokens", 0)), dt, data)


class TransformersBackend:
    _cache: dict = {}

    def __init__(self, model_id: str, max_new_tokens: int = 700, temperature: float = 0.0, seed: int = 0,
                 dtype: str = "bfloat16", device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = model_id.split("/")[-1]
        self.max_new_tokens, self.temperature, self.seed = max_new_tokens, temperature, seed
        key = (model_id, dtype, device)
        if key not in self._cache:                               # load once per process
            tok = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype)).to(device).eval()
            self._cache[key] = (tok, model)
        self.tok, self.model = self._cache[key]
        self.device = device

    def chat(self, messages: list, tools: list | None = None) -> LLMResponse:
        torch = self.torch
        enc = self.tok.apply_chat_template(_to_hf(messages), tools=tools, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(self.device)
        n_in = enc["input_ids"].shape[1]
        gen = {"max_new_tokens": self.max_new_tokens, "do_sample": self.temperature > 0}
        if self.temperature > 0:
            gen.update(temperature=self.temperature, top_p=0.95)
            torch.manual_seed(self.seed)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**enc, **gen)
        dt = time.perf_counter() - t0
        text = self.tok.decode(out[0, n_in:], skip_special_tokens=True)
        content, calls = parse_tool_calls(text)
        return LLMResponse(content, calls, int(n_in), int(out.shape[1] - n_in), dt, {"text": text})


TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_calls(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    calls = []
    for i, m in enumerate(TOOL_RE.finditer(text)):
        obj = _loads(m.group(1))
        if isinstance(obj, dict) and "name" in obj:
            calls.append({"id": f"call_{i}", "name": obj["name"], "arguments": obj.get("arguments", {})})
        else:
            calls.append({"id": f"call_{i}", "name": "__malformed__", "arguments": m.group(1)})
    content = TOOL_RE.sub("", text).strip()
    if not calls:                                   # small models sometimes drop the tags: accept a bare call object
        obj = _loads(content[content.find("{"):content.rfind("}") + 1]) if "{" in content else None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments"), dict):
            calls.append({"id": "untagged_0", "name": obj["name"], "arguments": obj["arguments"], "repaired": True})
            content = ""
    return content, calls


def _loads(s):
    if isinstance(s, dict):
        return s
    try:
        return json.loads(s) if s else {}
    except (TypeError, json.JSONDecodeError):
        return s


def _to_openai(messages):
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"id": c["id"], "type": "function",
                                "function": {"name": c["name"], "arguments": c["arguments"] if isinstance(c["arguments"], str) else json.dumps(c["arguments"])}}
                               for c in m["tool_calls"]]
        out.append(m)
    return out


def _to_hf(messages):
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"] if isinstance(c["arguments"], dict) else {}}}
                               for c in m["tool_calls"]]
        if m["role"] == "tool":
            m = {"role": "tool", "content": m["content"]}
        out.append(m)
    return out


def make_backend(spec: str, **kw):
    kind, _, rest = spec.partition(":")
    if kind == "openai":
        url, _, model = rest.partition("|")
        return OpenAICompatBackend(url, model, **kw)
    if kind == "transformers":
        return TransformersBackend(rest, **kw)
    raise ValueError(f"unknown backend spec {spec!r}")
