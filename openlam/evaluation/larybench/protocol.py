"""Shared, CPU-readable LARYBench task definitions."""
import json
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name("protocol.json").read_bytes())
TASKS = {task["dataset"]: task for task in PLAN["tasks"]}
