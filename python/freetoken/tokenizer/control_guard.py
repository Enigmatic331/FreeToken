"""Keep client-owned chat fields from becoming tokenizer control tokens.

Chat templates render trusted framing and untrusted request data into one string.
Encoding that string in one call loses the boundary: an added-token spelling in a
message, tool result, tool argument or schema becomes indistinguishable from the
same spelling emitted by the template.

The guard replaces added-token spellings in client data with private-use
placeholders before template rendering.  The rendered prompt is then encoded in
segments: template-written markers keep their registered ids, while each
placeholder is expanded to an ordinary-token spelling of the original text.
Prompts without a marker use the old whole-prompt encode unchanged.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

PLACEHOLDER_BASE = 0xF0000
PLACEHOLDER_LIMIT = 0xFFFFD
_PLACEHOLDER_RE = re.compile("[\U000F0000-\U000FFFFD]")


class ControlTokenGuard:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        get_added_vocab = getattr(tokenizer, "get_added_vocab", None)
        added = get_added_vocab() if callable(get_added_vocab) else {}
        added = {text: idx for text, idx in added.items() if isinstance(text, str) and text}
        self.reserved_ids = frozenset(added.values())
        self.enabled = bool(added)
        self._pattern = re.compile(_trie_pattern(added) + "|" + _PLACEHOLDER_RE.pattern)
        self._safe_cache: dict[str, list[int]] = {}
        self._wrap: tuple[list[int], list[int]] | None = None

    def neutralize(self, obj: Any) -> tuple[Any, list[str]]:
        """Copy ``obj`` while replacing client control strings with placeholders."""
        originals: list[str] = []
        indices: dict[str, int] = {}
        if not self.enabled:
            return obj, originals
        result = self._walk(obj, originals, indices)
        return (result, originals) if originals else (obj, originals)

    def contains_reserved(self, text: str) -> bool:
        return self.enabled and self._pattern.search(text) is not None

    def restore(self, text: str, originals: list[str]) -> str:
        return _PLACEHOLDER_RE.sub(
            lambda match: originals[self._index(match.group(), originals)], text
        )

    def encode(
        self,
        text: str,
        originals: list[str],
        encode_segment: Callable[[str], list[int]],
        *,
        add_special_tokens: bool,
    ) -> list[int]:
        ids: list[int] = []
        cursor = 0
        for match in _PLACEHOLDER_RE.finditer(text):
            if match.start() > cursor:
                ids.extend(encode_segment(text[cursor : match.start()]))
            ids.extend(self.safe_ids(originals[self._index(match.group(), originals)]))
            cursor = match.end()
        if cursor < len(text):
            ids.extend(encode_segment(text[cursor:]))
        if add_special_tokens:
            prefix, suffix = self._special_wrap(encode_segment)
            ids = prefix + ids + suffix
        return ids

    def safe_ids(self, text: str) -> list[int]:
        """Spell ``text`` without any registered added-token id."""
        cached = self._safe_cache.get(text)
        if cached is not None:
            return list(cached)
        ids = self._plain_ids(text)
        if self.reserved_ids.intersection(ids):
            if len(text) < 2:
                raise ValueError(f"cannot spell {text!r} without a reserved token")
            midpoint = len(text) // 2
            ids = self.safe_ids(text[:midpoint]) + self.safe_ids(text[midpoint:])
        if len(self._safe_cache) < 4096:
            self._safe_cache[text] = list(ids)
        return ids

    def _walk(self, obj: Any, originals: list[str], indices: dict[str, int]) -> Any:
        if isinstance(obj, str):
            return self._pattern.sub(
                lambda match: self._placeholder(match.group(), originals, indices), obj
            )
        if isinstance(obj, dict):
            out = {}
            for key, value in obj.items():
                new_key = self._walk(key, originals, indices) if isinstance(key, str) else key
                if key == "arguments" and isinstance(value, str):
                    out[new_key] = self._walk_json_string(value, originals, indices)
                else:
                    out[new_key] = self._walk(value, originals, indices)
            return out
        if isinstance(obj, list):
            return [self._walk(item, originals, indices) for item in obj]
        if isinstance(obj, tuple):
            return tuple(self._walk(item, originals, indices) for item in obj)
        return obj

    def _walk_json_string(
        self, value: str, originals: list[str], indices: dict[str, int]
    ) -> str:
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            return self._walk(value, originals, indices)
        if not isinstance(decoded, (dict, list)):
            return self._walk(value, originals, indices)
        before = len(originals)
        walked = self._walk(decoded, originals, indices)
        if len(originals) == before:
            return value
        return json.dumps(walked, ensure_ascii=False)

    @staticmethod
    def _placeholder(text: str, originals: list[str], indices: dict[str, int]) -> str:
        index = indices.get(text)
        if index is None:
            index = len(originals)
            code = PLACEHOLDER_BASE + index
            if code > PLACEHOLDER_LIMIT:
                raise ValueError("request holds too many reserved control-token strings")
            indices[text] = index
            originals.append(text)
        return chr(PLACEHOLDER_BASE + index)

    @staticmethod
    def _index(char: str, originals: list[str]) -> int:
        index = ord(char) - PLACEHOLDER_BASE
        if not 0 <= index < len(originals):
            raise ValueError("rendered prompt holds an unknown control-token placeholder")
        return index

    def _plain_ids(self, text: str) -> list[int]:
        try:
            ids = self.tokenizer(
                text, add_special_tokens=False, split_special_tokens=True
            )["input_ids"]
        except TypeError:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
        return _to_list(ids)

    def _special_wrap(
        self, encode_segment: Callable[[str], list[int]]
    ) -> tuple[list[int], list[int]]:
        if self._wrap is None:
            bare = encode_segment("a")
            full = _to_list(self.tokenizer.encode("a", add_special_tokens=True))
            for start in range(len(full) - len(bare) + 1):
                if full[start : start + len(bare)] == bare:
                    self._wrap = (full[:start], full[start + len(bare) :])
                    break
            else:
                raise ValueError("cannot locate text inside tokenizer special-token wrap")
        return list(self._wrap[0]), list(self._wrap[1])


def _trie_pattern(strings: Any) -> str:
    trie: dict[str, dict] = {}
    for text in strings:
        node = trie
        for char in text:
            node = node.setdefault(char, {})
        node[""] = {}

    def emit(node: dict[str, dict]) -> str:
        end = "" in node
        branches = [
            re.escape(char) + emit(child)
            for char, child in sorted(node.items())
            if char
        ]
        if not branches:
            return ""
        body = branches[0] if len(branches) == 1 and not end else "(?:" + "|".join(branches) + ")"
        return body + "?" if end else body

    return emit(trie) if trie else "(?!)"


def _to_list(ids: Any) -> list[int]:
    if hasattr(ids, "view"):
        return ids.view(-1).tolist()
    return list(ids)


__all__ = ["ControlTokenGuard", "PLACEHOLDER_BASE"]
