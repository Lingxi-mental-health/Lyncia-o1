"""Patient role bindings and the inventory of native patient implementations.

Live dialogue patients (``legacy_patient``, ``platform_patient``) and the recording
replay serve ``open/respond/close``. The training patients (``o1_patient``,
``relax_patient``) serve ``init_environment`` across processes and their original
native object in-process (``native_session``); ``respond`` is rejected for them.
``relax_patient`` selects its native engine with the ``engine`` variant: the default
Harness ``PatientEnv`` or the v2-tuned course patient the harness vendors from
``user/patient_env``.
"""
from __future__ import annotations

from runner.ports.roles import NativeReference as Ref
from runner.ports.roles import NativeRoleImplementation as Impl
from runner.ports.roles import ProviderBinding

PATIENT_AGENT = "user/patient-agent"
PLATFORM = "user/platform_agent_platform"
VERL_OMNI = "trainer/rl-verl-omni"
RELAX = "trainer/rl-relax"
OMNI = "benchmark/omni-psycheval"
PATIENT_ENV = "user/patient_env"
NOT_PROVIDED = ("owned source used in-process by the T3 / natural-v02 conversation generators; no dialogue provider is "
                "written yet, so the course adapter cannot be selected through the dialogue port")
TUNED_FOR_TRAINING = (NOT_PROVIDED + "; training selects the byte-identical harness copy through relax_patient "
                      "engine=v2_tuned, whose init_environment checks it against SOURCES.json")
NOT_DIALOGUE = ("init_environment binds the training environment for its launcher; it is not dialogue",
                "respond/open/close are not served: patient state lives in the native object, and a new "
                "process would have to regenerate earlier turns")

BINDINGS = (
    ProviderBinding(
        component_id="legacy_patient", role="patient", provider_version="0.2.0", interfaces=("dialogue",),
        operations=("open", "respond", "close"), handlers="user.providers.legacy:HANDLERS",
        native=(Ref(PATIENT_AGENT, "therapy_assistant/web/blueprints/practice_bp.py", "/api/practice/*",
                    "bearer login, start/reply/end, token stream terminated by data: [DONE]"),
                Ref(PATIENT_AGENT, "therapy_assistant.agents.practice_agent", "PracticeAgent", "the simulated visitor behind the API")),
        incompatibilities=("the course API (start_course/intake_reply) used by counselor-agent's simulation is not exposed",)),
    ProviderBinding(
        component_id="platform_patient", role="patient", provider_version="0.2.0", interfaces=("dialogue",),
        operations=("open", "respond", "close"), handlers="user.providers.platform:HANDLERS",
        native=(Ref(PLATFORM, "platform_backend/counselor-server/counselor_server/agents/practice", "/v1/practice/sessions/*",
                    "cookie login, turns stream planning/token/done/session_end; counselor_message_id dedup"),),
        incompatibilities=("voice practice audio is not carried by the text dialogue port",
                           "pinned member: never edited here, a changed base URL alone is not a legacy client")),
    ProviderBinding(
        component_id="replay_patient", role="patient", provider_version="0.2.0", interfaces=("dialogue",),
        operations=("open", "respond", "close"), handlers="user.providers.replay:HANDLERS", native=(),
        incompatibilities=("mode=replay only; never claims a live patient call and refuses a diverging counselor",)),
    ProviderBinding(
        component_id="o1_patient", role="patient", provider_version="0.2.0", interfaces=("environment", "native_session"),
        operations=("init_environment",), handlers="user.providers.o1:HANDLERS",
        native=(Ref(VERL_OMNI, "counsel_o1.env.patient.adapters", "PatientV1 | PatientV2", "PatientEnvironment.reset/step"),
                Ref(VERL_OMNI, "counsel_o1.components", "compose_components + construct", "Hydra patient=<version> component")),
        variants={"version": ("v1", "v2")}, variant_defaults={"version": "version"},
        session_factory="user.providers.native_sessions:open_o1_session", incompatibilities=NOT_DIALOGUE),
    ProviderBinding(
        component_id="relax_patient", role="patient", provider_version="0.2.0", interfaces=("environment", "native_session"),
        operations=("init_environment",), handlers="user.providers.relax:HANDLERS",
        native=(Ref(RELAX, "harness_rl.env.patient_env", "PatientEnv", "reset/reset_silent/step with hidden PatientState"),
                Ref(RELAX, "harness_rl.config", "patient_chat", "HARNESS_PATIENT_* read at import"),
                Ref(RELAX, "harness_rl.env.patient_v2_tuned", "V2TunedPatientEnv",
                    "engine=v2_tuned: vendored user/patient_env/v2_tuned on selfplay_v2 rows; library profile, "
                    "course_trace start state")),
        variants={"engine": ("default", "v2_tuned"), "backend": ("local", "qianfan"), "prompt": ("legacy", "psychagent")},
        variant_defaults={"engine": "engine", "backend": "backend", "prompt": "prompt"},
        session_factory="user.providers.native_sessions:open_relax_session", incompatibilities=NOT_DIALOGUE),
    ProviderBinding(
        component_id="omni_patient", role="patient", provider_version="0.2.0", interfaces=("dialogue",),
        operations=("open", "respond", "close"), handlers="user.providers.omni_patient:HANDLERS",
        native=(Ref(OMNI, "omnieval.dynamic.providers.visitor_llm", "LLMVisitor", "native profile/plan and END cue"),),
        incompatibilities=("client must speak first; supplied session plans, no implicit memory/goal evaluator",
                           "text only; unknown generations cannot be automatically resumed")),
    ProviderBinding(
        component_id="tiered_patient", role="patient", provider_version="0.2.0", interfaces=("dialogue",),
        operations=("open", "respond", "close"), handlers="user.providers.tiered_patient:HANDLERS",
        native=(Ref(OMNI, "tiered_bench.synth.patient", "patient_turn", "native disclosure-gated generation"),
                Ref(OMNI, "tiered_bench.synth.runner", "run_session", "native session-state lifecycle")),
        variants={"tier": ("T1", "T2", "T3")}, variant_defaults={"tier": "tier"},
        incompatibilities=("counselor must speak first; tier selects native state policy, not external counselor competence",
                           "native exchange caps remain truncated; not standard tiered benchmark evidence")),
    ProviderBinding(
        component_id="patient_agent_v2_tuned", role="patient", provider_version="0.2.13", interfaces=("environment",),
        operations=("init_environment",), handlers="user.providers.patient_agent_v2_tuned:HANDLERS",
        native=(Ref(PATIENT_ENV + "/v2_tuned", "env", "PatientEnvV2", "independent state per trajectory; external emotion truth"),),
        incompatibilities=("counselor-first frozen-session training only; no dialogue process operations",
                           "requires the source-bound Harness patient factory; no implicit legacy fallback")),
    ProviderBinding(
        component_id="patient_agent_v2_pro", role="patient", provider_version="0.2.19", interfaces=("environment",),
        operations=("init_environment",), handlers="user.providers.patient_agent_v2_pro:HANDLERS",
        native=(Ref(PATIENT_ENV + "/v2_pro", "env", "PatientEnvV2Pro", "independent state per trajectory; external emotion truth"),),
        incompatibilities=("counselor-first frozen-session training only; no dialogue process operations",
                           "requires the source-bound Harness patient factory; no implicit legacy fallback")),

)

NATIVE_IMPLEMENTATIONS = (
    Impl("patient-agent practice API", "patient", BINDINGS[0].native[0], "bound", "legacy_patient"),
    Impl("patient-agent PracticeAgent", "patient", BINDINGS[0].native[1], "bound", "legacy_patient"),
    Impl("platform practice platform", "patient", BINDINGS[1].native[0], "bound", "platform_patient"),
    Impl("counsel_o1 PatientV1/PatientV2", "patient", BINDINGS[3].native[0], "bound", "o1_patient"),
    Impl("Harness PatientEnv", "patient", BINDINGS[4].native[0], "bound", "relax_patient"),
    Impl("counselor-agent PatientServiceClient", "patient",
         Ref("assistant/counselor-agent", "src.simulation.patient_client", "PatientServiceClient", "async client of /api/practice and the course API"),
         "reference_only", reason="the counselor member's own client of the legacy patient service; legacy_patient binds the service"),
    Impl("PsychAgent ClientSimulator", "patient",
         Ref("thirdparties/psychagent", "src.sample.client.simulator", "ClientSimulator", "async per-turn utterance generator"),
         "incompatible", reason="driven by PsychAgent's own runner with its PublicMemory; the pinned psychagent component "
                                "exposes the counselor only and adding a patient needs a new provider and pinned revision"),
    Impl("OmniEval LLMVisitor", "patient",
         BINDINGS[5].native[0],
         "bound", "omni_patient"),
    Impl("OmniEval ReplayVisitor", "patient",
         Ref(OMNI, "omnieval.dynamic.providers.visitor_replay", "ReplayVisitor", "canned visitor lines"),
         "incompatible", reason="synthetic smoke lines, not a recording; replay_patient replays counselor.public/v1 bundles"),
    Impl("tiered_bench synth patient", "patient",
         BINDINGS[6].native[0],
         "bound", "tiered_patient"),
    Impl("course patient v2", "patient",
         Ref(PATIENT_ENV, "v2.course.bridge", "CoursePatientAdapter", "begin/patient_turn/end over PatientCourse + PatientEnvV2"),
         "reference_only", reason=NOT_PROVIDED),
    Impl("course patient v2-tuned", "patient",
         Ref(PATIENT_ENV, "v2_tuned.course.bridge", "CoursePatientAdapter", "same interface as v2; state-dynamics parameters only"),
         "reference_only", reason=TUNED_FOR_TRAINING),
    Impl("Harness v2-tuned course patient", "patient", BINDINGS[4].native[2], "bound", "relax_patient"),
    Impl("patient agent v2_tuned", "patient", BINDINGS[7].native[0], "bound", "patient_agent_v2_tuned"),
    Impl("patient agent v2_pro", "patient", BINDINGS[8].native[0], "bound", "patient_agent_v2_pro"),
)
