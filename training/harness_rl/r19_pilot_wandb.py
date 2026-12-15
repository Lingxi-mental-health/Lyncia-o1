"""Keep the online run identity stable across transient W&B gateway failures."""

import functools
import logging
import os
import time


def install(wandb):
    original = wandb.init
    if getattr(original, "_r19_pilot_online", False):
        return

    @functools.wraps(original)
    def init(*args, **kwargs):
        if os.environ.get("WANDB_MODE") == "offline":
            # Offline SDK writers cannot share the same .wandb file on the PFS.
            kwargs.pop("id", None)
            kwargs.pop("resume", None)
            return original(*args, **kwargs)
        # Relax supplies the primary ID to secondaries; primary/metrics create a run.
        if not kwargs.get("id"):
            kwargs["id"] = wandb.util.generate_id()
            kwargs.setdefault("resume", "allow")
        for attempt in range(4):
            try:
                return original(*args, **kwargs)
            except wandb.errors.CommError as exc:
                message = str(exc).lower()
                if (
                    attempt == 3
                    or "403" not in message
                    or "<!doctype html>" not in message
                    or wandb.run is not None
                ):
                    raise
                # The SDK may have registered the ID before the response failed.
                # Close the failed local service before resuming the same remote ID.
                wandb.teardown()
                logging.getLogger(__name__).warning(
                    "W&B initialization received gateway HTML 403; retrying run %s (%d/4)",
                    kwargs["id"],
                    attempt + 2,
                )
                time.sleep(2 ** (attempt + 1))

    init._r19_pilot_online = True
    wandb.init = init
