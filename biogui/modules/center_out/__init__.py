"""
Eight-target center-out task for the tongue cursor.

Pieces, kept apart so the loop can be closed later by adding a cursor source:
- config.py: config loading and validation;
- schedule.py: TrialSchedule, the target order;
- state_machine.py: TaskStateMachine, the timeline and planned cursor path;
- sources.py: CursorSource, ScriptedSource (open loop), DecodedSource (stub);
- session_log.py: sidecar frame log and session file;
- runner.py: TaskRunner, the per-frame loop;
- widget.py: CenterOutWidget, drawing only;
- controller.py: CenterOutController, the BIOGUI module.


Copyright 2026

Licensed under the Apache License, Version 2.0 (the "License");
...
"""

from .controller import CenterOutController

__all__ = ["CenterOutController"]
