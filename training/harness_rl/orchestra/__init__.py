"""Training-side orchestration layer mirroring the PsychAgent eval loop.

Roles (all mirror src/sample/runner.py in counselor_agent_eval/.../PsychAgent):
- schemas.py   canonical JSON interchange (SessionSummary / ClientProfile /
               CourseState) — also the production EverOS memory-write schema.
- renderer.py  jinja2 rendering of the shared counselor system template
               (byte-parity with PsychAgentPromptManager, see
               tests/test_template_parity.py).
- roles.py     offline summary/profile agents (NEVER imported from
               harness_rl.agent / harness_rl.env — rollout-time prompts must
               come exclusively from precomputed course-state files so GSPO
               groups stay byte-identical).
"""
