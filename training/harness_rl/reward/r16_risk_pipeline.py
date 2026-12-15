"""把输入已完整的风险批次提前执行，不改变批次边界或评分输入。"""

from __future__ import annotations

from harness_rl.reward import r16_judge as judge
from harness_rl.reward import r16_empathy as empathy
from harness_rl.util.judge_trace import ThreadPoolExecutor, event


class RiskInputs:
    def __init__(self):
        self.entries = []
        self.latest = ""
        self.history = ""
        self.turn_count = 0

    def append(self, turn):
        i = self.turn_count
        if self.latest:
            self.entries.append(
                (i, turn, dict(turn=i, patient_text=self.latest, context=self.history))
            )
        # 保留原评分路径对空轮次、格式重试及上一条患者发言的处理。
        self.history += "\n咨询师:" + turn.counselor_spoken + "\n来访者:" + turn.patient_utterance
        if turn.patient_utterance:
            self.latest = turn.patient_utterance
        self.turn_count += 1


class EarlyRisk:
    def __init__(self, *, workers=4, chat=None, empathy_modality=None):
        self.inputs = RiskInputs()
        self.pool = ThreadPoolExecutor(max_workers=max(1, workers))
        self.chat = chat
        self.jobs = []
        self.submitted = 0
        self.empathy_modality = empathy_modality
        self.empathy_inputs = empathy.EmpathyInputs()
        self.empathy_jobs = []
        self.empathy_submitted = 0

    def append(self, turn):
        self.inputs.append(turn)
        if self.empathy_modality is not None:
            self.empathy_inputs.append(turn)
        self.flush(complete_only=True)

    def flush(self, *, complete_only=False):
        while self.submitted < len(self.inputs.entries):
            batch = self.inputs.entries[self.submitted : self.submitted + 6]
            if complete_only and len(batch) < 6:
                break
            future = self.pool.submit(
                judge.score_risks, [entry for _, _, entry in batch], self.chat
            )
            self.jobs.append((batch, future))
            self.submitted += len(batch)
            event(
                "risk_batch_submitted",
                turn_ids=[i for i, _, _ in batch],
                during_dialogue=complete_only,
            )
        if self.empathy_modality is not None:
            while self.empathy_submitted < len(self.empathy_inputs.entries):
                batch = self.empathy_inputs.entries[
                    self.empathy_submitted : self.empathy_submitted + 6
                ]
                if complete_only and len(batch) < 6:
                    break
                future = self.pool.submit(
                    empathy.score_empathy, batch, self.empathy_modality, self.chat
                )
                self.empathy_jobs.append(future)
                self.empathy_submitted += len(batch)
                event(
                    "empathy_batch_submitted",
                    turn_ids=[e["t"] for e in batch],
                    during_dialogue=complete_only,
                )

    def close(self):
        # 未开始的请求可以取消；在途 HTTP 请求仍受现有传输超时约束。
        self.pool.shutdown(wait=False, cancel_futures=True)
