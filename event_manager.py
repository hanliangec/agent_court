"""Event definitions and triggers."""

import operator

SEVERITIES = ("low", "medium", "high", "critical")
CONDITION_OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def build_event(definition: dict, entry: dict) -> dict:
    """Combine a reusable definition with a scenario's entry for it.

    The entry may override the id, targets and trigger, so one definition can be
    used several times, or at different rounds in different scenarios.
    """
    overrides = {key: value for key, value in entry.items() if key != "event"}
    return {"id": entry["event"], "targets": "all", **definition, **overrides}


def find_field(world_state: dict, field: str) -> tuple[dict, str]:
    """Resolve a dotted path to (parent, key). Raises ValueError if it does not exist."""
    *parents, key = field.split(".")
    parent = world_state
    for name in parents:
        parent = parent.get(name) if isinstance(parent, dict) else None
    if not isinstance(parent, dict) or key not in parent:
        raise ValueError(f"the world state has no field {field!r}")
    return parent, key


def due_events(events: list[dict], round_number: int, world_state: dict) -> list[dict]:
    """Return the pending events that trigger at the start of this round."""
    return [
        event
        for event in events
        if event["status"] == "PENDING"
        and _is_due(event["definition"]["trigger"], round_number, world_state)
    ]


def _is_due(trigger: dict, round_number: int, world_state: dict) -> bool:
    if "round" in trigger:
        return trigger["round"] <= round_number
    return condition_holds(trigger["condition"], world_state)


def condition_holds(condition: dict, world_state: dict) -> bool:
    try:
        parent, key = find_field(world_state, condition["field"])
        return CONDITION_OPS[condition["op"]](parent[key], condition["value"])
    except (ValueError, TypeError):  # missing field, or values that cannot be compared
        return False


def event_text(definition: dict) -> str:
    return f"{definition['name']} (severity: {definition['severity']}). {definition['description']}"
