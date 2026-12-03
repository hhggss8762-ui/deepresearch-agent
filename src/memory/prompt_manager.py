"""
Unified short-term prompt memory manager.
"""

from __future__ import annotations

import threading
import uuid
from typing import Any

from .short_term import ShortTermMemory, Turn


_CHARS_PER_TOKEN = 3.5


class PromptMemoryManager:
    """Manage per-channel turn histories and render bounded prompts."""

    def __init__(
        self,
        session_id: str = "",
        max_prompt_tokens: int = 6000,
        recent_turns: int = 8,
        summary_turns: int = 12,
        max_turn_chars: int = 600,
    ) -> None:
        self.session_id = session_id or str(uuid.uuid4())
        self.max_prompt_tokens = max(512, int(max_prompt_tokens))
        self.recent_turns = max(2, int(recent_turns))
        self.summary_turns = max(2, int(summary_turns))
        self.max_turn_chars = max(120, int(max_turn_chars))
        self._lock = threading.RLock()
        self._channels: dict[str, ShortTermMemory] = {}

    def reset_all(self) -> None:
        with self._lock:
            self._channels.clear()

    def reset_channel(self, channel: str) -> None:
        with self._lock:
            self._channels[channel] = ShortTermMemory(session_id=f"{self.session_id}:{channel}")

    def add_turn(
        self,
        channel: str,
        role: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> Turn:
        with self._lock:
            memory = self._channels.get(channel)
            if memory is None:
                memory = ShortTermMemory(session_id=f"{self.session_id}:{channel}")
                self._channels[channel] = memory
            return memory.add_turn(role=role, content=content, metadata=metadata)

    def render_messages(self, channel: str) -> list[dict[str, Any]]:
        with self._lock:
            memory = self._channels.get(channel)
            if memory is None:
                return []
            turns = memory.get_history()
        return self._compress_turns(turns)

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "channels": len(self._channels),
                "channel_turns": {name: len(memory) for name, memory in self._channels.items()},
            }

    def _compress_turns(self, turns: list[Turn]) -> list[dict[str, Any]]:
        if not turns:
            return []

        system_turns = [t for t in turns if t.role == "system"]
        non_system_turns = [t for t in turns if t.role != "system"]

        recent_non_system = non_system_turns[-self.recent_turns :]
        older_non_system = non_system_turns[: -self.recent_turns] if len(non_system_turns) > self.recent_turns else []

        rendered: list[dict[str, Any]] = [self._turn_to_message(t) for t in system_turns]
        if older_non_system:
            rendered.append({"role": "system", "content": self._summarize_older_turns(older_non_system)})
        rendered.extend(self._turn_to_message(t) for t in recent_non_system)

        if self._estimate_tokens(rendered) <= self.max_prompt_tokens:
            return rendered

        trimmed_recent = list(recent_non_system)
        while len(trimmed_recent) > 2:
            trimmed_recent.pop(0)
            candidate = [self._turn_to_message(t) for t in system_turns]
            if older_non_system:
                candidate.append({"role": "system", "content": self._summarize_older_turns(older_non_system)})
            candidate.extend(self._turn_to_message(t) for t in trimmed_recent)
            if self._estimate_tokens(candidate) <= self.max_prompt_tokens:
                return candidate

        final_messages = [self._turn_to_message(t) for t in system_turns]
        if older_non_system:
            final_messages.append({"role": "system", "content": self._summarize_older_turns(older_non_system)})
        final_messages.extend(self._truncate_message(self._turn_to_message(t)) for t in trimmed_recent)
        return final_messages

    def _summarize_older_turns(self, turns: list[Turn]) -> str:
        selected = turns[-self.summary_turns :]
        omitted = max(0, len(turns) - len(selected))
        lines = ["Earlier conversation summary:"]
        if omitted > 0:
            lines.append(f"- ({omitted} earlier turns omitted)")
        for turn in selected:
            compact = " ".join(turn.content.split())
            if len(compact) > 180:
                compact = compact[:177] + "..."
            lines.append(f"- [{turn.role}] {compact}")
        return "\n".join(lines)

    @staticmethod
    def _turn_to_message(turn: Turn) -> dict[str, Any]:
        payload = {"role": turn.role, "content": turn.content}
        if turn.metadata:
            payload.update(turn.metadata)
        return payload

    def _truncate_message(self, message: dict[str, Any]) -> dict[str, Any]:
        msg = dict(message)
        content = str(msg.get("content", "") or "")
        if len(content) > self.max_turn_chars:
            msg["content"] = content[: self.max_turn_chars - 3] + "..."
        return msg

    @staticmethod
    def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
        total_chars = 0
        for msg in messages:
            total_chars += len(str(msg.get("content", "") or ""))
            total_chars += 16
        return int(total_chars / _CHARS_PER_TOKEN)
