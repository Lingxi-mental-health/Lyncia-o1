"""counselor_agent_harness_rl — Agentic RL harness for the counseling agent.

Current contracts and ownership are documented in docs/index.md:

- schema/  : closed sets (emotion / skill / macro-stage) + four-tag action format
- data/    : persona pool (datasets/psycheval) + PsychEval benchmark seed parser
- env/     : patient environment (qianfan-driven) + outer harness (plan/homework/memory injection)
- reward/  : format gate + verifiable per-turn rewards + session outcome
- agent/   : episode/course orchestration and external Relax protocol
- service/ : authenticated HTTP boundary and atomic course persistence
- settings : validated deployment options (no model imports)
"""

__version__ = "0.0.15"
