"""Stage-specific judge defaults, applied after shared service discovery."""

C3_JUDGE_MODEL = "deepseek-v4.1-flash"
C3_JUDGE_RETRIES = 3
CLOUD_JUDGE_STAGES = ("C3",)
JUDGE_RETRY_STAGES = ("C3", "C5")
C5_JUDGE_MODEL = "qwen3.5-9b"


def stage_judge_env(stage, env):
    """C3 uses cloud Flash; C5 uses local Qwen alongside separate v6 Flash.

    Explicit HARNESS_<stage>_JUDGE_* settings allow controlled reproductions. Local
    endpoints remain available for the patient/extractor and readiness checks;
    HARNESS_JUDGE_BACKEND selects which transport the reward judge actually uses.
    """
    if env.get("HARNESS_R18") == "1":
        return dict(
            HARNESS_JUDGE_BACKEND="qianfan",
            HARNESS_JUDGE_MODEL=env.get("DEEPSEEK_4_1_FLASH_MODEL_NAME", C3_JUDGE_MODEL),
            HARNESS_JUDGE_SHARED_V6_QUOTA="1",
            HARNESS_JUDGE_TRANSPORT_RETRIES="3",
            HARNESS_R16_EARLY_EMPATHY="0",
        )
    resolved = {}
    if stage in JUDGE_RETRY_STAGES:
        defaults = dict(
            MODEL=C3_JUDGE_MODEL, BACKEND="qianfan", TRANSPORT_RETRIES=str(C3_JUDGE_RETRIES)
        )
        if stage == "C5":
            defaults.update(MODEL=C5_JUDGE_MODEL, BACKEND="local")
        resolved.update(
            {
                "HARNESS_JUDGE_" + key: env.get(f"HARNESS_{stage}_JUDGE_" + key, value)
                for key, value in defaults.items()
            }
        )
    empathy = env.get(f"HARNESS_{stage}_EMPATHY_BACKEND", env.get("HARNESS_EMPATHY_BACKEND"))
    if empathy is not None:
        if empathy not in ("inherit", "qianfan"):
            raise ValueError("Empathy backend must be inherit or qianfan")
        resolved["HARNESS_EMPATHY_BACKEND"] = empathy
    return resolved
