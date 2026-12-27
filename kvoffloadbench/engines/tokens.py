"""Token streams shared by the emulated and the real engine.

Both engines must see the same prompt lengths and the same shared prefixes for
their numbers to be comparable, so the padding lives in one place.
"""

from __future__ import annotations

import hashlib
from typing import Any

from kvoffloadbench.engines.base import GenerationRequest


class PromptBuilder:
    """Tokenise a request and extend it to its target prompt length.

    Requests in the same prefix group are extended with the same stream, so a
    longer turn keeps the shorter one as an exact token prefix; different
    groups never share padding.
    """

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.vocab_size = int(getattr(tokenizer, "vocab_size", 50257) or 50257)
        self._group_streams: dict[str, list[int]] = {}

    def build(self, req: GenerationRequest) -> list[int]:
        ids = [int(t) for t in self.tokenizer.encode(req.text, add_special_tokens=False)]
        target = req.prompt_tokens or len(ids)
        if len(ids) >= target:
            return ids[:target]
        return ids + self._filler(req.prefix_group or req.request_id, target - len(ids))

    def _filler(self, group: str, count: int) -> list[int]:
        stream = self._group_streams.get(group)
        if stream is None:
            low = 1000
            span = max(1, self.vocab_size - low)
            stream = [
                low
                + int.from_bytes(hashlib.sha256(f"{group}:{i}".encode()).digest()[:4], "big") % span
                for i in range(2048)
            ]
            self._group_streams[group] = stream
        reps = count // len(stream) + 1
        return (stream * reps)[:count]
