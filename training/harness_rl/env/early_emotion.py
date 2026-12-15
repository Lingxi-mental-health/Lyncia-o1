"""Overlap independent SFT emotion judgments with the remaining dialogue."""

from __future__ import annotations

from harness_rl.env import state_extractor
from harness_rl.util.judge_trace import ThreadPoolExecutor, event


class EarlyEmotion:
    def __init__(self, *, workers: int):
        self.pool = ThreadPoolExecutor(max_workers=max(1, min(workers, 8)))
        self.items = []
        self.futures = []

    def append(self, context: list[str], utterance: str) -> None:
        # Snapshot before the next policy/patient turn extends the transcript.
        context = list(context)
        index = len(self.items)
        self.items.append((context, utterance))
        future = None
        if utterance.strip():
            entry = dict(_turn=index, context=context, utterance=utterance)
            # Preserve the SFT prompt, grammar, normalization and strict failure
            # handling of the existing path, with one independent sequence.
            future = self.pool.submit(state_extractor.extract_emotion_batch, [entry])
            event("emotion_turn_submitted", patient_index=index, during_dialogue=True)
        self.futures.append(future)

    def collect(self, items: list[tuple[list[str], str]]) -> list[dict]:
        # Fail closed if an isolated retry, opener or closing turn was misaligned.
        if items != self.items:
            raise ValueError("early emotion inputs differ from final trajectory")
        extracted = []
        for future in self.futures:
            if future is None:
                extracted.append({})
                continue
            values = future.result()
            if len(values) != 1:
                raise ValueError("early emotion response count mismatch")
            extracted.append(values[0])
        return extracted

    def close(self) -> None:
        # In-flight HTTP calls retain their existing timeout; cancel queued work
        # when the episode fails or the rollout discards its group.
        self.pool.shutdown(wait=False, cancel_futures=True)
