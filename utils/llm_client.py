"""Deterministic client for the labeling LLM: the local, pinned vLLM server, or a cloud OpenAI-style endpoint.

Every call is a single chat completion with a fixed seed, at temperature 0 unless the
caller asks for the server's default sampling, so a re-run of the same prompt on the
same server returns the same text. Thinking is
off unless `thinking=True`; the reasoning block is then removed from the reply. The model id and revision are recorded by
the caller, not here. Cloud models (`zyphra_llm`) are not pinned: the provider can change them between runs.
"""
from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor

DEFAULT_BASE_URL = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8010/v1")
DEFAULT_MODEL = "Qwen/Qwen3-8B"
ZYPHRA_BASE_URL = "https://api.zyphracloud.com/api/v1"


class Pending:
    def __init__(self, fut: Future):
        self._fut = fut

    def wait(self) -> str:
        return self._fut.result()


class LocalLLM:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_MODEL,
                 max_workers: int = 32, thinking: bool = False, max_tokens: int = 400,
                 api_key: str | None = None, template_kwargs: bool = True):
        """`template_kwargs`: send vLLM's chat_template_kwargs (the thinking switch); off for cloud endpoints, whose
        reasoning models think always and return the reasoning outside the message content."""
        from openai import OpenAI
        self.model = model
        self.thinking, self.max_tokens, self.template_kwargs = thinking, max_tokens, template_kwargs
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                             timeout=600, max_retries=3)
        self.pool = ThreadPoolExecutor(max_workers=max_workers)

    def _call(self, prompt: str, seed: int = 0, greedy: bool = True) -> str:
        # greedy: temperature 0. Otherwise no sampling parameter is sent and the server applies the model's
        # generation_config.json (Qwen3.8-27B: temperature 1.0, top_k 20, top_p 0.95); the seed keeps it repeatable.
        kw = {"temperature": 0} if greedy else {}
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}],
            seed=seed, max_tokens=self.max_tokens, **kw,
            extra_body={"chat_template_kwargs": {"enable_thinking": self.thinking}} if self.template_kwargs else None)
        text = r.choices[0].message.content or ""
        return text.rsplit("</think>", 1)[-1] if self.thinking else text

    def submit(self, prompt: str, seed: int = 0, greedy: bool = True) -> Pending:
        return Pending(self.pool.submit(self._call, prompt, seed, greedy))


def zyphra_llm(model: str, max_workers: int = 16, max_tokens: int = 16000) -> LocalLLM:
    """A Zyphra Cloud model; the key comes from $ZYPHRA_API_KEY or ~/.config/zyphra/api_key (never the repo)."""
    key = os.environ.get("ZYPHRA_API_KEY")
    if not key:
        p = os.path.expanduser("~/.config/zyphra/api_key")
        key = open(p).read().strip() if os.path.exists(p) else None
    if not key:
        raise SystemExit("set ZYPHRA_API_KEY or write the key to ~/.config/zyphra/api_key")
    return LocalLLM(ZYPHRA_BASE_URL, model, max_workers=max_workers, thinking=True, max_tokens=max_tokens,
                    api_key=key, template_kwargs=False)


class FailoverLLM:
    """Several identical servers behind one `submit`: calls start on the next server in turn and move on to the others
    when a server refuses or errors (a dead engine answers 500 or not at all), so one crashed server costs nothing but
    its share of throughput. Raises only if every server fails the call."""

    def __init__(self, llms: list[LocalLLM], max_workers: int = 128):
        import itertools
        self.llms, self._rr = llms, itertools.count()
        self.pool = ThreadPoolExecutor(max_workers=max_workers)
        self.dead: set[int] = set()

    def _call(self, prompt: str, seed: int, greedy: bool) -> str:
        start = next(self._rr)
        err = None
        order = [(start + i) % len(self.llms) for i in range(len(self.llms))]
        for i in sorted(order, key=lambda j: j in self.dead):      # known-dead servers last
            try:
                text = self.llms[i]._call(prompt, seed, greedy)
                self.dead.discard(i)
                return text
            except Exception as ex:  # noqa: BLE001
                err = ex
                self.dead.add(i)
        raise RuntimeError(f"all {len(self.llms)} servers failed: {err!r}")

    def submit(self, prompt: str, seed: int = 0, greedy: bool = True) -> Pending:
        return Pending(self.pool.submit(self._call, prompt, seed, greedy))
