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

    The padding stands for the context a group shares (document, history), so it
    comes first and the request's own text last. Two requests of one group share
    a prefix as long as the shorter one's padding; different groups share none.
    With the padding last, any change in the text would shift every token after
    it and nothing could be reused.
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
        return self._filler(req.prefix_group or req.request_id, target - len(ids)) + ids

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
