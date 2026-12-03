"""
Shared memory store with candidate filtering and LLM-based conflict checks.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from typing import Any, Optional

import numpy as np

from src.memory.embedder import Embedder
from src.memory.long_term import ConflictRecord, LongTermMemory, MemoryEntry
from src.utils.tracing import trace_retriever


logger = logging.getLogger(__name__)

_DEDUP_THRESHOLD = 0.92
_CONFLICT_LOW = 0.65
_CONFLICT_HIGH = 0.92
_EVIDENCE_WEIGHTS = {"primary": 1.0, "secondary": 0.8, "inference": 0.6}

_NEGATION_WORDS = {
    "not",
    "no",
    "never",
    "without",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "doesn't",
    "don't",
    "didn't",
    "cannot",
    "can't",
    "won't",
    "shouldn't",
    "wouldn't",
    "couldn't",
    "不",
    "没",
    "无",
    "未",
    "非",
    "否",
}
_ANTONYM_PAIRS: list[tuple[set[str], set[str]]] = [
    (
        {"increase", "rise", "grow", "up", "higher", "增长", "上升", "提高", "扩大"},
        {"decrease", "fall", "drop", "down", "lower", "下降", "降低", "缩减"},
    ),
    (
        {"support", "agree", "positive", "strong", "支持", "赞成", "积极", "强"},
        {"oppose", "disagree", "negative", "weak", "反对", "消极", "弱"},
    ),
    ({"success", "successful", "成功"}, {"failure", "failed", "失败"}),
    ({"high", "large", "big", "高", "大"}, {"low", "small", "tiny", "低", "小"}),
]


def _normalize_vec(embedding: list[float] | np.ndarray) -> Optional[np.ndarray]:
    vec = np.array(embedding, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        return None
    return vec / norm


def _is_semantically_opposite(claim_a: str, claim_b: str) -> bool:
    ca = claim_a.lower()
    cb = claim_b.lower()

    a_has_neg = any(w in ca for w in _NEGATION_WORDS)
    b_has_neg = any(w in cb for w in _NEGATION_WORDS)
    if a_has_neg != b_has_neg:
        def _strip_neg(text: str) -> set[str]:
            words = set(text.split())
            for w in _NEGATION_WORDS:
                words.discard(w)
            return words

        stripped_a = _strip_neg(ca)
        stripped_b = _strip_neg(cb)
        union_words = len(stripped_a | stripped_b)
        if union_words > 0 and len(stripped_a & stripped_b) / union_words > 0.5:
            return True

    for pos_set, neg_set in _ANTONYM_PAIRS:
        a_has_pos = any(w in ca for w in pos_set)
        a_has_neg_word = any(w in ca for w in neg_set)
        b_has_pos = any(w in cb for w in pos_set)
        b_has_neg_word = any(w in cb for w in neg_set)
        if (a_has_pos and b_has_neg_word) or (a_has_neg_word and b_has_pos):
            return True

    return False


class SharedMemoryStore:
    _JUNK_PATTERNS = [
        re.compile(r"i'm ready to help", re.I),
        re.compile(r"hello|hi there|你好|您好", re.I),
        re.compile(r"error\s*:\s*error code:\s*\d+", re.I),
        re.compile(r"^\s*error\s*:\s*", re.I),
        re.compile(r"could you please|请问您想要|您想让我", re.I),
    ]

    def __init__(
        self,
        db_path: str = "memory.db",
        embedder: Optional[Embedder] = None,
        session_id: str = "",
        llm_policy: Optional[Any] = None,
        candidate_limit: int = 256,
        recent_window_days: int = 30,
    ) -> None:
        self.lt = LongTermMemory(db_path=db_path)
        self.embedder = embedder or Embedder()
        self._lock = threading.RLock()
        self.session_id = session_id
        self.llm_policy = llm_policy
        self.candidate_limit = max(8, int(candidate_limit))
        self.recent_window_seconds = max(1, int(recent_window_days)) * 86400.0

        self._entry_ids: list[str] = []
        self._embeddings: np.ndarray = np.zeros((0, self.embedder.dim), dtype=np.float32)
        self._entries_cache: dict[str, MemoryEntry] = {}
        self._entry_pos: dict[str, int] = {}

        self._rebuild_index()

    def _rebuild_index(self) -> None:
        entries = self.lt.get_all_entries(session_id=self.session_id or None)
        with self._lock:
            self._entry_ids = [e.entry_id for e in entries]
            self._entries_cache = {e.entry_id: e for e in entries}
            self._entry_pos = {entry_id: idx for idx, entry_id in enumerate(self._entry_ids)}
            if entries:
                mat = np.array([e.embedding for e in entries], dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms[norms < 1e-9] = 1.0
                self._embeddings = mat / norms
            else:
                self._embeddings = np.zeros((0, self.embedder.dim), dtype=np.float32)
        scope = f"session={self.session_id}" if self.session_id else "all sessions"
        logger.info(
            f"Memory index rebuilt: {len(entries)} entries loaded ({scope}, candidate_limit={self.candidate_limit}, "
            f"recent_window_days={int(self.recent_window_seconds // 86400)})"
        )

    def _add_to_index(self, entry: MemoryEntry) -> None:
        vec = _normalize_vec(entry.embedding)
        if vec is None:
            return
        with self._lock:
            self._entry_ids.append(entry.entry_id)
            self._entries_cache[entry.entry_id] = entry
            self._entry_pos[entry.entry_id] = len(self._entry_ids) - 1
            if self._embeddings.shape[0] == 0:
                self._embeddings = vec.reshape(1, -1)
            else:
                self._embeddings = np.vstack([self._embeddings, vec.reshape(1, -1)])

    def _remove_from_index(self, entry_id: str) -> None:
        with self._lock:
            idx = self._entry_pos.get(entry_id)
            if idx is None:
                return
            self._entry_ids.pop(idx)
            self._entries_cache.pop(entry_id, None)
            self._entry_pos = {eid: i for i, eid in enumerate(self._entry_ids)}
            if self._embeddings.shape[0] > 0:
                self._embeddings = np.delete(self._embeddings, idx, axis=0)

    def _is_junk(self, entry: MemoryEntry) -> bool:
        claim = entry.claim or ""
        if len(claim.strip()) < 30:
            return True
        if entry.confidence < 0.3:
            return True
        return any(pat.search(claim) for pat in self._JUNK_PATTERNS)

    def _candidate_entry_ids_for_write(
        self,
        topic: str,
        exclude_entry_id: Optional[str] = None,
    ) -> list[str]:
        if not self._entry_ids:
            return []

        now = time.time()
        cutoff = now - self.recent_window_seconds
        topic = (topic or "").strip().lower()

        with self._lock:
            # Prefer same-topic and recent entries.
            same_topic_recent = [
                entry_id
                for entry_id in self._entry_ids
                if entry_id != exclude_entry_id
                and (entry := self._entries_cache.get(entry_id)) is not None
                and (entry.topic or "").strip().lower() == topic
                and entry.timestamp >= cutoff
            ]
            if len(same_topic_recent) >= self.candidate_limit:
                same_topic_recent.sort(key=lambda eid: self._entries_cache[eid].timestamp, reverse=True)
                return same_topic_recent[: self.candidate_limit]

            same_topic_all = [
                entry_id
                for entry_id in self._entry_ids
                if entry_id != exclude_entry_id
                and entry_id not in same_topic_recent
                and (entry := self._entries_cache.get(entry_id)) is not None
                and (entry.topic or "").strip().lower() == topic
            ]

            recent_all = [
                entry_id
                for entry_id in self._entry_ids
                if entry_id != exclude_entry_id
                and entry_id not in same_topic_recent
                and entry_id not in same_topic_all
                and (entry := self._entries_cache.get(entry_id)) is not None
                and entry.timestamp >= cutoff
            ]

            fallback = [
                entry_id
                for entry_id in self._entry_ids
                if entry_id != exclude_entry_id
                and entry_id not in same_topic_recent
                and entry_id not in same_topic_all
                and entry_id not in recent_all
            ]

        same_topic_recent.sort(key=lambda eid: self._entries_cache[eid].timestamp, reverse=True)
        same_topic_all.sort(key=lambda eid: self._entries_cache[eid].timestamp, reverse=True)
        recent_all.sort(key=lambda eid: self._entries_cache[eid].timestamp, reverse=True)
        fallback.sort(key=lambda eid: self._entries_cache[eid].timestamp, reverse=True)

        merged = same_topic_recent + same_topic_all + recent_all + fallback
        return merged[: self.candidate_limit]

    def _candidate_rows(
        self,
        vec: np.ndarray,
        entry_ids: list[str],
    ) -> list[tuple[str, float]]:
        if not entry_ids:
            return []
        with self._lock:
            rows: list[tuple[str, float]] = []
            for entry_id in entry_ids:
                idx = self._entry_pos.get(entry_id)
                if idx is None:
                    continue
                sim = float(self._embeddings[idx].dot(vec))
                rows.append((entry_id, sim))
        rows.sort(key=lambda x: x[1], reverse=True)
        return rows

    @trace_retriever(name="memory.put", tags=["m4", "memory"])
    def put(self, entry: MemoryEntry) -> str:
        if self._is_junk(entry):
            logger.info(
                f"[M4] Junk entry rejected (conf={entry.confidence:.2f}, len={len(entry.claim)}): "
                f"{entry.claim[:60]}..."
            )
            return entry.entry_id

        if not entry.embedding:
            entry.embedding = self.embedder.encode(entry.claim)

        duplicate_id = self._find_duplicate(entry)
        if duplicate_id:
            existing = self.lt.get_entry(duplicate_id)
            if existing and entry.confidence > existing.confidence:
                entry.entry_id = duplicate_id
                entry.timestamp = max(entry.timestamp, existing.timestamp)
                entry.session_id = self.session_id
                self.lt.insert_entry(entry)
                self._remove_from_index(duplicate_id)
                self._add_to_index(entry)
                logger.info(f"Merged entry {duplicate_id} with higher confidence.")
            else:
                logger.info(f"Duplicate detected, kept existing {duplicate_id}.")
            return duplicate_id

        entry.session_id = self.session_id
        self.lt.insert_entry(entry)
        self._add_to_index(entry)
        self._detect_conflicts(entry)
        return entry.entry_id

    def _find_duplicate(self, entry: MemoryEntry) -> Optional[str]:
        if self._embeddings.shape[0] == 0:
            return None
        vec = _normalize_vec(entry.embedding)
        if vec is None:
            return None
        candidate_ids = self._candidate_entry_ids_for_write(entry.topic)
        candidates = self._candidate_rows(vec, candidate_ids)
        if candidates and candidates[0][1] > _DEDUP_THRESHOLD:
            return candidates[0][0]
        return None

    def _detect_conflicts(self, new_entry: MemoryEntry) -> None:
        if self._embeddings.shape[0] == 0:
            return
        vec = _normalize_vec(new_entry.embedding)
        if vec is None:
            return
        candidate_ids = self._candidate_entry_ids_for_write(
            new_entry.topic,
            exclude_entry_id=new_entry.entry_id,
        )
        for existing_id, sim in self._candidate_rows(vec, candidate_ids):
            if not (_CONFLICT_LOW < sim < _CONFLICT_HIGH):
                continue
            existing = self._entries_cache.get(existing_id)
            if existing is None:
                continue
            if self._conflict_already_recorded(existing.entry_id, new_entry.entry_id):
                continue
            if self._judge_conflict(existing, new_entry):
                conflict = ConflictRecord(
                    conflict_id=str(uuid.uuid4()),
                    entry_id_1=existing.entry_id,
                    entry_id_2=new_entry.entry_id,
                    claim_1=existing.claim,
                    claim_2=new_entry.claim,
                    similarity=float(sim),
                    status="open",
                )
                self.lt.insert_conflict(conflict)
                logger.info(
                    f"Conflict detected between {existing.entry_id} and {new_entry.entry_id}: sim={sim:.3f}"
                )

    def _conflict_already_recorded(self, entry_id_1: str, entry_id_2: str) -> bool:
        pair = {entry_id_1, entry_id_2}
        for conflict in self.lt.get_conflicts(status="open"):
            if {conflict.entry_id_1, conflict.entry_id_2} == pair:
                return True
        return False

    def _judge_conflict(self, existing: MemoryEntry, new_entry: MemoryEntry) -> bool:
        if self.llm_policy is not None:
            prompt = (
                "You are checking whether two memory claims are materially conflicting.\n"
                "Return exactly one token: CONFLICT or NOT_CONFLICT.\n\n"
                f"Claim A: {existing.claim}\n"
                f"Source A: {existing.source}\n"
                f"Confidence A: {existing.confidence:.2f}\n"
                f"Evidence A: {existing.evidence_type}\n\n"
                f"Claim B: {new_entry.claim}\n"
                f"Source B: {new_entry.source}\n"
                f"Confidence B: {new_entry.confidence:.2f}\n"
                f"Evidence B: {new_entry.evidence_type}\n\n"
                "Mark CONFLICT only when both claims cannot be true at the same time or they make "
                "materially incompatible attributions about the same fact."
            )
            try:
                resp = self.llm_policy([{"role": "user", "content": prompt}])
                content = self._extract_policy_content(resp).strip().upper()
                if content.startswith("CONFLICT"):
                    return True
                if content.startswith("NOT_CONFLICT"):
                    return False
            except Exception as ex:
                logger.warning(f"LLM conflict judge failed, fallback to heuristic: {ex}")
        return _is_semantically_opposite(existing.claim, new_entry.claim)

    @staticmethod
    def _extract_policy_content(resp: Any) -> str:
        if hasattr(resp, "content"):
            return str(resp.content or "")
        if isinstance(resp, dict):
            return str(resp.get("content", "") or "")
        return str(resp or "")

    @trace_retriever(name="memory.query", tags=["m4", "memory"])
    def query_by_similarity(
        self,
        query: str,
        top_k: int = 5,
        min_sim: float = 0.50,
    ) -> list[tuple[MemoryEntry, float]]:
        if self._embeddings.shape[0] == 0:
            return []
        q_vec = _normalize_vec(self.embedder.encode(query))
        if q_vec is None:
            return []

        # Query path has no reliable topic, so use a recent-window prefilter first.
        now = time.time()
        cutoff = now - self.recent_window_seconds
        with self._lock:
            recent_ids = [
                entry_id
                for entry_id in self._entry_ids
                if (entry := self._entries_cache.get(entry_id)) is not None and entry.timestamp >= cutoff
            ]
            candidate_ids = recent_ids[: self.candidate_limit] if recent_ids else list(self._entry_ids[-self.candidate_limit :])

        results = []
        for entry_id, sim in self._candidate_rows(q_vec, candidate_ids):
            if sim < min_sim:
                continue
            entry = self._entries_cache.get(entry_id)
            if entry:
                results.append((entry, sim))
            if len(results) >= top_k:
                break
        return results

    def query_by_topic(self, topic: str) -> list[MemoryEntry]:
        return self.lt.query_by_topic(topic)

    def get_conflicts(self, status: Optional[str] = None) -> list[ConflictRecord]:
        return self.lt.get_conflicts(status=status)

    def resolve_conflict(
        self,
        conflict_id: str,
        strategy: str,
        llm_policy: Optional[Any] = None,
    ) -> Optional[MemoryEntry]:
        conflicts = self.lt.get_conflicts()
        target = next((c for c in conflicts if c.conflict_id == conflict_id), None)
        if target is None:
            logger.warning(f"Conflict {conflict_id} not found.")
            return None

        entry_1 = self.lt.get_entry(target.entry_id_1)
        entry_2 = self.lt.get_entry(target.entry_id_2)
        if entry_1 is None or entry_2 is None:
            logger.warning("One or both entries missing, marking dismissed.")
            self.lt.update_conflict_resolution(conflict_id, "dismissed")
            return None

        winner: Optional[MemoryEntry] = None
        if strategy == "majority_vote":
            winner = self._resolve_by_majority(entry_1, entry_2)
        elif strategy == "source_weight":
            winner = self._resolve_by_source_weight(entry_1, entry_2)
        elif strategy == "llm_judge":
            if llm_policy is None:
                raise ValueError("llm_judge strategy requires llm_policy")
            winner = self._resolve_by_llm(entry_1, entry_2, llm_policy)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        if winner is not None:
            self.lt.update_conflict_resolution(
                conflict_id,
                "resolved",
                resolution=winner.entry_id,
            )
            logger.info(f"Conflict {conflict_id} resolved by {strategy}: {winner.entry_id}")
        return winner

    def _resolve_by_majority(self, e1: MemoryEntry, e2: MemoryEntry) -> Optional[MemoryEntry]:
        topic_entries = self.lt.query_by_topic(e1.topic)
        count_1 = sum(1 for e in topic_entries if e.claim == e1.claim)
        count_2 = sum(1 for e in topic_entries if e.claim == e2.claim)
        if count_1 >= count_2:
            return e1
        return e2

    def _resolve_by_source_weight(self, e1: MemoryEntry, e2: MemoryEntry) -> Optional[MemoryEntry]:
        w1 = _EVIDENCE_WEIGHTS.get(e1.evidence_type, 0.5) * e1.confidence
        w2 = _EVIDENCE_WEIGHTS.get(e2.evidence_type, 0.5) * e2.confidence
        if w1 >= w2:
            return e1
        return e2

    def _resolve_by_llm(
        self,
        e1: MemoryEntry,
        e2: MemoryEntry,
        llm_policy: Any,
    ) -> Optional[MemoryEntry]:
        prompt = (
            "Choose which claim is more credible. Return exactly one token: A or B.\n\n"
            f"A source: {e1.source}\n"
            f"A confidence: {e1.confidence:.2f}\n"
            f"A evidence_type: {e1.evidence_type}\n"
            f"A claim: {e1.claim}\n\n"
            f"B source: {e2.source}\n"
            f"B confidence: {e2.confidence:.2f}\n"
            f"B evidence_type: {e2.evidence_type}\n"
            f"B claim: {e2.claim}\n"
        )
        try:
            resp = llm_policy([{"role": "user", "content": prompt}])
            content = self._extract_policy_content(resp).strip().upper()
            if content.startswith("A"):
                return e1
            if content.startswith("B"):
                return e2
        except Exception as ex:
            logger.warning(f"LLM judge failed: {ex}")
        return self._resolve_by_source_weight(e1, e2)

    def evict(self, max_entries: int = 10000) -> int:
        current_count = self.lt.count_entries(session_id=self.session_id or None)
        if current_count <= max_entries:
            return 0

        to_remove = current_count - max_entries
        low_score_entries = self.lt.get_lowest_score_entries(
            limit=to_remove,
            session_id=self.session_id or None,
        )
        removed = 0
        for entry_id, score in low_score_entries:
            conflicts = self.lt.get_conflicts(status="open")
            has_conflict = any(
                c.entry_id_1 == entry_id or c.entry_id_2 == entry_id
                for c in conflicts
            )
            if has_conflict:
                logger.info(f"Protected entry {entry_id} from eviction (open conflict).")
                continue
            if self.lt.delete_entry(entry_id):
                self._remove_from_index(entry_id)
                removed += 1
                logger.info(f"Evicted entry {entry_id} (score={score:.4f}).")
        return removed

    def get_context_for_query(self, query: str, max_tokens: int = 4000) -> str:
        entries_with_sim = self.query_by_similarity(query, top_k=10, min_sim=0.55)
        if not entries_with_sim:
            return ""

        now = time.time()

        def _score(entry: MemoryEntry, sim: float) -> float:
            days_old = max((now - entry.timestamp) / 86400.0, 0.0)
            recency = np.exp(-days_old / 30.0)
            return sim * entry.confidence * recency

        entries_with_sim.sort(key=lambda x: _score(x[0], x[1]), reverse=True)

        max_chars = int(max_tokens * 3.5)
        parts: list[str] = []
        current_chars = 0
        header = "## Relevant Background Knowledge\n"
        current_chars += len(header)
        parts.append(header)

        for entry, sim in entries_with_sim:
            block = (
                f"- [{entry.topic}] {entry.claim}\n"
                f"  source: {entry.source} | confidence: {entry.confidence:.2f} | "
                f"evidence_type: {entry.evidence_type} | similarity: {sim:.2f}\n"
            )
            if current_chars + len(block) > max_chars:
                break
            parts.append(block)
            current_chars += len(block)

        return "".join(parts)

    def __len__(self) -> int:
        return self.lt.count_entries(session_id=self.session_id or None)

    def list_sessions(self) -> list[dict[str, Any]]:
        return self.lt.get_sessions()
