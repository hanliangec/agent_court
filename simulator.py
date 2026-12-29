"""Loads configuration, and creates, loads and runs simulations."""

import copy
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from agent import SUMMARY_SCHEMA, Agent, parse_reply, parse_summary, reply_schema
from event_manager import (
    CONDITION_OPS,
    SEVERITIES,
    build_event,
    due_events,
    event_text,
    find_field,
)
from llm import LLMConfig, LLMError, merge_llm_config
from storage import Storage

log = logging.getLogger(__name__)

NUMBER = (int, float)
TEXT_LIST = [str]
# Ids are file names. Lowercase only, because Windows ignores case in file names.
ID_PATTERN = re.compile(r"[a-z0-9_-]+")

LLM_FIELDS = {
    "base_url": str,
    "model": str,
    "temperature": NUMBER,
    "max_tokens": int,
    "timeout_seconds": NUMBER,
}
LLM_OPTIONAL = {"api_key_env": (str, type(None)), "num_ctx": int, "think": bool}

REPLY_ATTEMPTS = 3


class ConfigError(Exception):
    """A configuration file is missing or invalid."""


@dataclass
class Simulation:
    id: str
    status: str
    current_round: int
    scenario: dict  # immutable snapshot
    world_state: dict
    agents: list[Agent]
    events: list[dict]
    messages: list[dict]
    turns: list[dict]  # of the current round
    round_done: bool   # the current round has its checkpoint


# --- Configuration ----------------------------------------------------------


def _read_json(path: Path):
    try:
        # utf-8-sig also accepts the byte order mark some Windows editors add.
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ConfigError(f"file not found: {path}") from None
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"{path}: invalid JSON: {error}") from error


def _has_type(value, kind) -> bool:
    if isinstance(kind, list):
        return isinstance(value, list) and all(_has_type(item, kind[0]) for item in value)
    if isinstance(value, bool):  # Python treats True as an int; the config must not
        return kind is bool
    if isinstance(value, str) and not value.strip():
        return False
    return isinstance(value, kind)


def _type_name(kind) -> str:
    if isinstance(kind, list):
        return f"list of {_type_name(kind[0])}"
    if isinstance(kind, tuple):
        return " or ".join(_type_name(k) for k in kind)
    names = {str: "non-empty text", dict: "object", int: "integer", float: "number", bool: "true or false"}
    return names.get(kind, "null")


def _check(data, where: str, required: dict, optional: dict | None = None) -> None:
    """Check field names and types. Unknown fields are errors, to catch typos."""
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected an object")
    fields = {**required, **(optional or {})}
    if missing := required.keys() - data.keys():
        raise ConfigError(f"{where}: missing {', '.join(sorted(missing))}")
    if unknown := data.keys() - fields.keys():
        raise ConfigError(
            f"{where}: unknown {', '.join(sorted(unknown))} (allowed: {', '.join(fields)})"
        )
    for name, value in data.items():
        if not _has_type(value, fields[name]):
            raise ConfigError(f"{where}: {name} must be {_type_name(fields[name])}")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _check_id(value: str, where: str) -> None:
    _require(
        ID_PATTERN.fullmatch(value) is not None,
        f"{where}: invalid id {value!r} (use lowercase letters, digits, _ and -)",
    )


def _check_llm_ranges(llm: dict, where: str) -> None:
    _require(llm.get("temperature", 0) >= 0, f"{where}: temperature must be 0 or more")
    _require(llm.get("max_tokens", 1) >= 1, f"{where}: max_tokens must be 1 or more")
    _require(llm.get("timeout_seconds", 1) > 0, f"{where}: timeout_seconds must be above 0")


def _check_context(llm: dict, where: str) -> None:
    num_ctx = llm.get("num_ctx", LLMConfig.num_ctx)
    _require(
        num_ctx >= 2 * llm["max_tokens"],
        f"{where}: num_ctx must be at least twice max_tokens, to leave room for the prompt",
    )


def load_settings(path: Path) -> dict:
    """Load settings.json. It may be absent, since resuming only needs the database."""
    settings = _read_json(path) if path.exists() else {}
    _check(
        settings,
        str(path),
        {},
        {"database_path": str, "log_level": str, "default_scenario": str, "llm": dict,
         "max_parallel_agents": int},
    )
    settings = {
        "database_path": "data/simulator.db",
        "log_level": "INFO",
        "max_parallel_agents": 4,
        **settings,
    }
    _require(settings["max_parallel_agents"] >= 1, f"{path}: max_parallel_agents must be 1 or more")
    _require(
        settings["log_level"] in ("DEBUG", "INFO", "WARNING", "ERROR"),
        f"{path}: log_level must be DEBUG, INFO, WARNING or ERROR",
    )
    if "llm" in settings:
        _check(settings["llm"], f"{path}: llm", LLM_FIELDS, LLM_OPTIONAL)
        _check_llm_ranges(settings["llm"], f"{path}: llm")
        _check_context(settings["llm"], f"{path}: llm")
    return settings


def _load_agent(config_dir: Path, agent_id: str, llm_defaults: dict) -> dict:
    _check_id(agent_id, "scenario agents")
    path = config_dir / "agents" / f"{agent_id}.json"
    agent = _read_json(path)
    _check(
        agent,
        str(path),
        {"name": str, "role": str, "personality": str, "goals": TEXT_LIST},
        {"expertise": TEXT_LIST, "knowledge": TEXT_LIST, "instructions": TEXT_LIST, "llm": dict},
    )
    overrides = agent.get("llm", {})
    _check(overrides, f"{path}: llm", {}, {**LLM_FIELDS, **LLM_OPTIONAL})
    _check_llm_ranges(overrides, f"{path}: llm")
    llm = merge_llm_config(llm_defaults, overrides)
    _check_context(llm, f"{path}: llm")
    return {
        "expertise": [],
        "knowledge": [],
        "instructions": [],
        **agent,
        "llm": llm,
    }


def _load_event(config_dir: Path, entry: dict, agent_ids: list[str]) -> dict:
    changeable = {"targets": (str, list), "trigger": dict}
    _check(entry, "scenario events", {"event": str}, {"id": str, **changeable})
    _check_id(entry["event"], "scenario events")
    path = config_dir / "events" / f"{entry['event']}.json"
    definition = _read_json(path)
    _check(
        definition,
        str(path),
        {"name": str, "type": str, "description": str, "severity": str},
        changeable,
    )
    event = build_event(definition, entry)
    where = f"event {event['id']}"
    _check_id(event["id"], where)
    _require(
        event["severity"] in SEVERITIES, f"{where}: severity must be one of {', '.join(SEVERITIES)}"
    )

    targets = event["targets"]
    if targets != "all":
        _require(
            bool(targets) and _has_type(targets, TEXT_LIST),
            f'{where}: targets must be "all" or a list of agent ids',
        )
        unknown = [target for target in targets if target not in agent_ids]
        _require(not unknown, f"{where}: targets not in this scenario: {', '.join(unknown)}")

    _require("trigger" in event, f"{where}: needs a trigger in its file or in the scenario")
    trigger = event["trigger"]
    _check(trigger, f"{where}: trigger", {}, {"round": int, "condition": dict})
    _require(len(trigger) == 1, f"{where}: trigger needs either round or condition")
    if "round" in trigger:
        _require(trigger["round"] >= 1, f"{where}: round must be 1 or more")
    else:
        condition = trigger["condition"]
        _require(
            condition.keys() == {"field", "op", "value"},
            f"{where}: condition needs field, op and value",
        )
        _require(_has_type(condition["field"], str), f"{where}: condition field must be text")
        _require(
            condition["op"] in CONDITION_OPS,
            f"{where}: condition op must be one of {' '.join(CONDITION_OPS)}",
        )
    return event


def load_scenario(
    config_dir: Path, scenario_id: str, llm_defaults: dict
) -> tuple[dict, dict[str, dict]]:
    """Return the complete scenario, with its events filled in, and its agents by id."""
    _check_id(scenario_id, "scenario")
    path = config_dir / "scenarios" / f"{scenario_id}.json"
    scenario = _read_json(path)
    _check(
        scenario,
        str(path),
        {
            "name": str,
            "description": str,
            "background": str,
            "objectives": TEXT_LIST,
            "world_state": dict,
            "agents": TEXT_LIST,
            "settings": dict,
        },
        {"initial_conditions": TEXT_LIST, "rules": TEXT_LIST, "events": [dict]},
    )
    _check(scenario["settings"], f"{path}: settings", {"max_rounds": int}, {"steps_per_round": int})
    _require(scenario["settings"]["max_rounds"] >= 1, f"{path}: max_rounds must be 1 or more")
    _require(
        scenario["settings"].get("steps_per_round", 1) >= 1,
        f"{path}: steps_per_round must be 1 or more",
    )

    agent_ids = scenario["agents"]
    _require(bool(agent_ids), f"{path}: needs at least one agent")
    _require(len(set(agent_ids)) == len(agent_ids), f"{path}: an agent is listed twice")
    agents = {agent_id: _load_agent(config_dir, agent_id, llm_defaults) for agent_id in agent_ids}

    events = [_load_event(config_dir, entry, agent_ids) for entry in scenario.get("events", [])]
    event_ids = [event["id"] for event in events]
    _require(
        len(set(event_ids)) == len(event_ids),
        f'{path}: two events share an id; give one of them its own "id"',
    )

    scenario = {"initial_conditions": [], "rules": [], **scenario, "events": events}
    return scenario, agents


# --- Simulation lifecycle ---------------------------------------------------


def create_simulation(
    storage: Storage, config_dir: Path, scenario_id: str, settings: dict
) -> Simulation:
    _require("llm" in settings, "settings.json: llm is required to create a simulation")
    scenario, agents = load_scenario(config_dir, scenario_id, settings["llm"])
    simulation_id = uuid.uuid4().hex
    storage.create_simulation(simulation_id, scenario, agents)
    log.info("Created simulation %s from scenario %s", simulation_id, scenario_id)
    # Read it back, so new and resumed simulations take exactly the same path.
    return load_simulation(storage, simulation_id)


def load_simulation(storage: Storage, simulation_id: str) -> Simulation:
    data = storage.load_simulation(simulation_id)
    data["agents"] = [Agent(**agent) for agent in data["agents"]]
    log.info("Loaded simulation %s", simulation_id)
    return Simulation(**data)


def inject_event(
    storage: Storage,
    config_dir: Path,
    simulation_id: str,
    event_id: str,
    round_number: int | None = None,
    targets: list[str] | None = None,
) -> dict:
    """Add an event from config/events to an existing simulation, even while it runs.

    A running simulation picks it up when it starts its next round.
    """
    sim = load_simulation(storage, simulation_id)
    next_round = sim.current_round + 1
    max_rounds = sim.scenario["settings"]["max_rounds"]
    _require(next_round <= max_rounds, "this simulation has no rounds left for a new event")
    if round_number is None:
        round_number = next_round
    _require(
        next_round <= round_number <= max_rounds,
        f"round must be between {next_round} and {max_rounds}",
    )
    used = {event["definition"]["id"] for event in sim.events}
    unique_id, number = event_id, 2
    while unique_id in used:  # the same event may happen more than once
        unique_id, number = f"{event_id}_{number}", number + 1
    entry = {"event": event_id, "id": unique_id, "trigger": {"round": round_number}}
    if targets:
        entry["targets"] = targets
    event = _load_event(config_dir, entry, [agent.id for agent in sim.agents])
    storage.add_event(simulation_id, event)
    log.info("Event %s will happen at the start of round %d", unique_id, round_number)
    return event


# --- Running ----------------------------------------------------------------


def run_simulation(
    storage: Storage,
    simulation_id: str,
    chat: Callable[..., str],
    max_parallel_agents: int = 4,
    stop_after: int | None = None,
) -> Simulation:
    """Run until the last round, or pause after stop_after rounds.

    Continues exactly where the database says the simulation stopped.
    """
    storage.claim(simulation_id)
    sim = load_simulation(storage, simulation_id)
    if sim.status == "COMPLETED":
        log.info("This simulation is already completed")
        return sim
    max_rounds = sim.scenario["settings"]["max_rounds"]
    rounds_run = 0
    _set_status(storage, sim, "RUNNING")
    try:
        while not (sim.round_done and sim.current_round >= max_rounds):
            if rounds_run == stop_after:
                _set_status(storage, sim, "PAUSED")
                return sim
            _run_round(storage, sim, chat, max_parallel_agents)
            rounds_run += 1
            time.sleep(60)
        _set_status(storage, sim, "COMPLETED")
    except KeyboardInterrupt:
        _set_status(storage, sim, "PAUSED")
    except Exception as error:
        _set_status(storage, sim, "FAILED", str(error))
        raise
    return sim


def _set_status(storage: Storage, sim: Simulation, status: str, error: str | None = None) -> None:
    storage.set_status(sim.id, status, error)
    sim.status = status
    log.info("Simulation %s is %s", sim.id, status)


def _run_round(storage: Storage, sim: Simulation, chat: Callable, max_parallel: int) -> None:
    if sim.round_done:
        _start_round(storage, sim)
    else:
        log.info("--- Continuing round %d ---", sim.current_round)
    for step in range(sim.scenario["settings"].get("steps_per_round", 1)):
        _summarize_histories(storage, sim, step, chat, max_parallel)
        _collect_proposals(storage, sim, step, chat, max_parallel)
        _apply_proposals(storage, sim, step)
    storage.save_checkpoint(
        sim.id,
        sim.current_round,
        {
            "world_state": sim.world_state,
            "agent_states": {agent.id: agent.state for agent in sim.agents},
            "events": {event["definition"]["id"]: event["status"] for event in sim.events},
        },
    )
    sim.round_done = True


def _start_round(storage: Storage, sim: Simulation) -> None:
    round_number = sim.current_round + 1
    log.info("--- Round %d ---", round_number)
    sim.events = storage.load_events(sim.id)  # may have been injected by another process
    due = due_events(sim.events, round_number, sim.world_state)
    messages = [
        _message(round_number, None, event["definition"]["targets"], event_text(event["definition"]))
        for event in due
    ]
    storage.start_round(
        sim.id, round_number, [event["definition"]["id"] for event in due], messages
    )
    for event in due:
        event.update(status="TRIGGERED", triggered_round=round_number)
    sim.current_round, sim.turns, sim.round_done = round_number, [], False
    _add_messages(sim, messages)


def _summarize_histories(
    storage: Storage, sim: Simulation, step: int, chat: Callable, max_parallel: int
) -> None:
    """Condense old messages, in parallel, for every agent whose prompt became too long.

    Each agent has its own summary, because private messages must stay private. The
    messages themselves stay in the database; only the prompts get shorter.
    """
    answered = {turn["agent_id"] for turn in sim.turns if turn["step"] == step}
    with ThreadPoolExecutor(max_parallel) as pool:
        futures = {}
        for agent in sim.agents:
            if agent.id in answered:
                continue
            lines = agent.lines_to_summarize(
                sim.scenario, sim.world_state, sim.agents, sim.messages, sim.current_round, step
            )
            if lines:
                futures[pool.submit(_summarize, agent, lines, chat)] = agent
        try:
            for future in as_completed(futures):
                agent, changes = futures[future], future.result()
                if changes:
                    state = {**agent.state, **changes}
                    storage.save_agent_state(sim.id, agent.id, state)
                    agent.state = state
                    log.info("Summarized older messages for %s", agent.name)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def _summarize(agent: Agent, lines: list[tuple[int, str]], chat: Callable) -> dict:
    """Runs in a worker thread. Returns the changes to the agent's state.

    Usually one request. More if the lines do not fit in one prompt, for example when
    resuming a long simulation that has no summaries yet.
    """
    changes = {}
    summary = agent.state.get("summary", "")
    while lines:
        prompt, count = agent.summary_prompt(summary, [line for _, line in lines])
        for _ in range(REPLY_ATTEMPTS):
            try:
                summary = parse_summary(chat(agent.llm, prompt, SUMMARY_SCHEMA))
                break
            except ValueError as error:
                log.warning("%s gave an unusable summary: %s", agent.name, error)
        else:
            break  # keep what worked; the next step tries the rest again
        changes = {"summary": summary, "summarized": lines[count - 1][0]}
        lines = lines[count:]
    return changes


def _collect_proposals(
    storage: Storage, sim: Simulation, step: int, chat: Callable, max_parallel: int
) -> None:
    """Ask, in parallel, every agent that has no saved proposal for this step.

    Nothing is applied until all have answered, so everyone sees the same state.
    Worker threads only talk to the LLM; this thread does all the saving.
    """
    answered = {turn["agent_id"] for turn in sim.turns if turn["step"] == step}
    agent_ids = [agent.id for agent in sim.agents]
    schema = reply_schema(agent_ids)
    failure = None
    with ThreadPoolExecutor(max_parallel) as pool:
        futures = {}
        for agent in sim.agents:
            if agent.id not in answered:
                prompt = agent.build_prompt(
                    sim.scenario, sim.world_state, sim.agents, sim.messages, sim.current_round, step
                )
                futures[pool.submit(_ask, agent, prompt, schema, agent_ids, chat)] = agent
        try:
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                try:
                    proposal = future.result()
                except LLMError as error:
                    # Keep the answers already on their way, but ask nobody else.
                    failure = failure or error
                    pool.shutdown(wait=False, cancel_futures=True)
                    continue
                agent_id = futures[future].id
                turn_id = storage.save_proposal(
                    sim.id, sim.current_round, step, agent_id, proposal
                )
                sim.turns.append(
                    {"id": turn_id, "step": step, "agent_id": agent_id, "status": "PROPOSED",
                     "proposal": proposal}
                )
        except KeyboardInterrupt:
            log.info("Pausing. Waiting for the LLM requests that are already running...")
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    if failure:
        raise failure


def _ask(agent: Agent, prompt: list[dict], schema: dict, agent_ids: list[str], chat: Callable) -> dict:
    """Runs in a worker thread. An agent that keeps giving unusable replies skips its turn."""
    problem = ""
    for _ in range(REPLY_ATTEMPTS):
        try:
            return parse_reply(chat(agent.llm, prompt, schema), agent.id, agent_ids)
        except ValueError as error:
            problem = str(error)
            log.warning("%s gave an unusable reply: %s", agent.name, problem)
    return {"messages": [], "actions": [], "notes": agent.state.get("notes", ""), "error": problem}


def _apply_proposals(storage: Storage, sim: Simulation, step: int) -> None:
    """Apply one turn at a time. The first agent rotates, so nobody is always first."""
    turns = {turn["agent_id"]: turn for turn in sim.turns if turn["step"] == step}
    start = (sim.current_round + step) % len(sim.agents)
    for agent in sim.agents[start:] + sim.agents[:start]:
        turn = turns[agent.id]
        if turn["status"] == "APPLIED":
            continue
        proposal = turn["proposal"]
        messages = [
            _message(sim.current_round, agent.id, message["to"], message["content"])
            for message in proposal["messages"]
        ]
        world_state = copy.deepcopy(sim.world_state)
        results = []
        for action in proposal["actions"]:
            try:
                change = apply_action(world_state, action)
                results.append({"accepted": True, "change": change})
                text, recipients = f"{agent.name}: {action['description']} ({change})", "all"
            except ValueError as error:
                results.append({"accepted": False, "reason": str(error)})
                text = f"Your action was rejected: {action['description']} ({error})"
                recipients = [agent.id]
            messages.append(_message(sim.current_round, None, recipients, text))
        state = {**agent.state, "notes": proposal["notes"]}
        storage.apply_turn(
            sim.id, turn["id"], agent.id, {"actions": results}, messages, world_state, state
        )
        # Memory follows the database, never the other way round.
        turn["status"], sim.world_state, agent.state = "APPLIED", world_state, state
        _add_messages(sim, messages)


def _message(round_number: int, sender_id: str | None, recipients, content: str) -> dict:
    return {
        "round": round_number, "sender_id": sender_id, "recipients": recipients, "content": content
    }


def _add_messages(sim: Simulation, messages: list[dict]) -> None:
    for message in messages:
        sim.messages.append(message)
        to = message["recipients"]
        log.info(
            "%s%s: %s",
            message["sender_id"] or "*",
            "" if to == "all" else f" -> {', '.join(to)}",
            message["content"],
        )


def apply_action(world_state: dict, action: dict) -> str:
    """Change world_state in place and describe the change. Raises ValueError to reject."""
    op, field, value = action["op"], action["field"], action["value"]
    parent, key = find_field(world_state, field)
    old = parent[key]
    is_number = isinstance(value, NUMBER) and not isinstance(value, bool)
    old_is_number = isinstance(old, NUMBER) and not isinstance(old, bool)

    if op == "set":
        if isinstance(old, (dict, list)):
            raise ValueError(f"{field} cannot be replaced as a whole")
        if old is not None and type(old) is not type(value) and not (is_number and old_is_number):
            raise ValueError(f"{field} needs the same type of value as {old!r}")
        new = value
    elif op == "increment":
        if not (is_number and old_is_number):
            raise ValueError(f"{field} and the value must both be numbers")
        new = round(old + value, 6)
        if old >= 0 > new:
            raise ValueError(f"not enough {field}: only {old} left")
    else:
        if not isinstance(old, list):
            raise ValueError(f"{field} is not a list")
        if op == "append":
            if value in old:
                raise ValueError(f"{field} already contains {value!r}")
            old.append(value)
            return f"{field}: added {value}"
        if value not in old:
            raise ValueError(f"{field} does not contain {value!r}")
        old.remove(value)
        return f"{field}: removed {value}"
    parent[key] = new
    return f"{field}: {old} -> {new}"
