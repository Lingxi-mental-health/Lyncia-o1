"""Counselor-workspace backend of the Harness/Relax trainer (TrainingBackend and identity ports).

The workspace adaptors under ``trainer/.adaptor/relax_*`` only bootstrap this repository as
cwd and dispatch the protocol here. The workspace contracts (schemas, validators, task
builder, source identity) are injected through :class:`port.WorkspacePort`; nothing in
this package imports the workspace, so the harness keeps running standalone.

Modules are named after their workspace component id: ``relax_train`` (prepare, submit,
collect, reconcile, export_model), ``relax_harness`` and ``relax_reward`` (validate).
``recipes/`` holds the workspace run recipes of this backend.
"""
