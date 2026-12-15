"""Install curriculum hooks in the driver before Ray serializes deployments."""

import os
import runpy
import sys


def configure_agent_route(argv):
    """Apply inside the episode command: the managed login shell reloads proxy settings."""
    index = argv.index("--agent-command") + 1
    argv[index] = "env no_proxy='*' NO_PROXY='*' " + argv[index]


def main():
    from harness_rl.relax_patches import install

    if os.environ.get("HARNESS_R19") == "1":
        configure_agent_route(sys.argv)
        # Relax sends train/rollout metrics to the live shared run on this route.
        sys.argv.append("--no-use-metrics-service")
        if os.environ.get("WANDB_MODE") == "offline":
            sys.argv.extend(["--wandb-mode", "offline"])
    install()
    runpy.run_module("relax.entrypoints.train", run_name="__main__")


if __name__ == "__main__":
    main()
