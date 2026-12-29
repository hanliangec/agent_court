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
    condition_holds,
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

# What field_rules can allow. An "increment" action is an increase or a decrease.
RULE_OPS = ("set", "increase", "decrease", "append", "remove")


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
        _check_condition(trigger["condition"], where)
    return event


def _check_condition(condition: dict, where: str) -> None:
    _require(
        condition.keys() == {"field", "op", "value"},
        f"{where}: condition needs field, op and value",
    )
    _require(_has_type(condition["field"], str), f"{where}: condition field must be text")
    _require(
        condition["op"] in CONDITION_OPS,
        f"{where}: condition op must be one of {' '.join(CONDITION_OPS)}",
    )


def _for_agent(field: str, agent_id: str) -> str:
    return field.replace("{agent}", agent_id)


def _check_field(world_state: dict, field: str, agent_ids: list[str], where: str) -> None:
    """The field must exist from the start, for every agent if it contains {agent}."""
    for agent_id in agent_ids:
        try:
            find_field(world_state, _for_agent(field, agent_id))
        except ValueError as error:
            raise ConfigError(f"{where}: {error}") from None


def _check_elimination(scenario: dict, path: Path) -> None:
    agent_ids, world_state = scenario["agents"], scenario["world_state"]
    left = scenario["settings"].get("end_when_agents_left")
    if "elimination" not in scenario:
        _require(left is None, f"{path}: end_when_agents_left needs an elimination")
        return
    where = f"{path}: elimination"
    elimination = scenario["elimination"]
    _check(elimination, where, {"condition": dict}, {"announcement": str})
    condition = elimination["condition"]
    _check_condition(condition, where)
    _require("{agent}" in condition["field"], f"{where}: condition field must contain {{agent}}")
    _check_field(world_state, condition["field"], agent_ids, where)
    for agent_id in agent_ids:
        _require(
            not _is_out(scenario, world_state, agent_id), f"{where}: {agent_id} is out from the start"
        )
    _require(
        left is None or 0 <= left < len(agent_ids),
        f"{path}: end_when_agents_left must be at least 0 and below the number of agents",
    )


def _check_field_rules(scenario: dict, path: Path) -> None:
    for rule in scenario.get("field_rules", []):
        where = f"{path}: field_rules"
        _check(
            rule, where, {"field": str},
            {"owner_ops": list, "other_ops": list, "min": NUMBER, "max": NUMBER,
             "max_change": NUMBER},
        )
        where += f" {rule['field']}"
        _require(len(rule) > 1, f"{where}: the rule does not limit anything")
        for ops in (rule.get("owner_ops", []), rule.get("other_ops", [])):
            _require(
                all(op in RULE_OPS for op in ops), f"{where}: ops must be among {', '.join(RULE_OPS)}"
            )
        _require(
            "owner_ops" not in rule or "{agent}" in rule["field"],
            f"{where}: owner_ops needs a field with {{agent}}",
        )
        _require(
            rule.get("min", 0) <= rule.get("max", rule.get("min", 0)),
            f"{where}: min must not be above max",
        )
        _require(rule.get("max_change", 1) > 0, f"{where}: max_change must be above 0")
        _check_field(scenario["world_state"], rule["field"], scenario["agents"], where)


def _check_round_effects(scenario: dict, path: Path) -> None:
    where = f"{path}: round_effects"
    for effect in scenario.get("round_effects", []):
        timing = {"from_round": int, "to_round": int}
        while effect:
            _check(
                effect, where, {"field": str, "change": NUMBER},
                {"message": str, "otherwise": dict, **timing},
            )
            _check_field(scenario["world_state"], effect["field"], scenario["agents"], where)
            for agent_id in scenario["agents"]:
                field = _for_agent(effect["field"], agent_id)
                parent, key = find_field(scenario["world_state"], field)
                _require(_has_type(parent[key], NUMBER), f"{where}: {field} must be a number")
            effect, timing = effect.get("otherwise"), {}  # only the first has its own timing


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
        {"initial_conditions": TEXT_LIST, "rules": TEXT_LIST, "events": [dict],
         "elimination": dict, "field_rules": [dict], "round_effects": [dict]},
    )
    _check(
        scenario["settings"], f"{path}: settings", {"max_rounds": int},
        {"steps_per_round": int, "end_when_agents_left": int},
    )
    _require(scenario["settings"]["max_rounds"] >= 1, f"{path}: max_rounds must be 1 or more")
    _require(
        scenario["settings"].get("steps_per_round", 1) >= 1,
        f"{path}: steps_per_round must be 1 or more",
    )

    agent_ids = scenario["agents"]
    _require(bool(agent_ids), f"{path}: needs at least one agent")
    _require(len(set(agent_ids)) == len(agent_ids), f"{path}: an agent is listed twice")
    _check_elimination(scenario, path)
    _check_field_rules(scenario, path)
    _check_round_effects(scenario, path)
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
    _require(not _is_over(sim), "this simulation has already ended")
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
    """Run until the last round or until few enough agents are left, or pause after stop_after rounds.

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
        while not (sim.round_done and (sim.current_round >= max_rounds or _is_over(sim))):
            if rounds_run == stop_after:
                _set_status(storage, sim, "PAUSED")
                return sim
            _run_round(storage, sim, chat, max_parallel_agents)
            rounds_run += 1
            time.sleep(60)
        _set_status(storage, sim, "COMPLETED")
        if "elimination" in sim.scenario:
            left = [agent.name for agent in sim.agents if not agent.eliminated]
            log.info("Still in at the end: %s", ", ".join(left) or "nobody")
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
    if not sim.turns:
        _eliminate_agents(storage, sim)  # the effects of a new round can be fatal
    # When resuming, the steps before the last one with turns are completely finished.
    first_step = max((turn["step"] for turn in sim.turns), default=0)
    for step in range(first_step, sim.scenario["settings"].get("steps_per_round", 1)):
        if _is_over(sim):
            break
        _summarize_histories(storage, sim, step, chat, max_parallel)
        _collect_proposals(storage, sim, step, chat, max_parallel)
        _apply_proposals(storage, sim, step)
        _eliminate_agents(storage, sim)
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


def _apply_round_effects(sim: Simulation, world_state: dict, round_number: int) -> list[dict]:
    """Change world_state as the scenario's round_effects say, and return the messages.

    An effect with {agent} happens to every agent that is still in, in the order in which
    they act this round. If a field has too little left, "otherwise" happens instead.
    """
    agents = [agent for agent in sim.agents if not agent.eliminated]
    start = round_number % len(agents) if agents else 0
    messages = []
    for effect in sim.scenario.get("round_effects", []):
        if not effect.get("from_round", 1) <= round_number <= effect.get("to_round", round_number):
            continue
        everyone = "{agent}" not in json.dumps(effect)
        for agent in [None] if everyone else agents[start:] + agents[:start]:
            part = effect
            while True:
                field = part["field"] if everyone else _for_agent(part["field"], agent.id)
                parent, key = find_field(world_state, field)
                new = round(parent[key] + part["change"], 6)
                if new >= 0 or "otherwise" not in part:
                    break
                part = part["otherwise"]
            parent[key] = max(new, 0) if part["change"] < 0 else new
            if "message" in part:
                to = "all" if everyone else [agent.id]
                messages.append(_message(round_number, None, to, part["message"]))
    return messages


def _is_out(scenario: dict, world_state: dict, agent_id: str) -> bool:
    condition = scenario["elimination"]["condition"]
    field = _for_agent(condition["field"], agent_id)
    return condition_holds({**condition, "field": field}, world_state)


def _is_over(sim: Simulation) -> bool:
    left = sum(not agent.eliminated for agent in sim.agents)
    return left <= sim.scenario["settings"].get("end_when_agents_left", 0)


def _eliminate_agents(storage: Storage, sim: Simulation) -> None:
    """Take out, for good, the agents that meet the scenario's elimination condition.

    This happens after a whole step, because everyone acts at the same moment: agents
    can still act in the step in which they are eliminated.
    """
    if "elimination" not in sim.scenario:
        return
    out = [
        agent for agent in sim.agents
        if not agent.eliminated and _is_out(sim.scenario, sim.world_state, agent.id)
    ]
    if not out:
        return
    text = sim.scenario["elimination"].get("announcement", "{name} is eliminated.")
    messages = [
        _message(sim.current_round, None, "all", text.replace("{name}", agent.name)) for agent in out
    ]
    states = {agent.id: {**agent.state, "eliminated": sim.current_round} for agent in out}
    storage.eliminate(sim.id, states, messages)
    for agent in out:
        agent.state = states[agent.id]
    _add_messages(sim, messages)


def _start_round(storage: Storage, sim: Simulation) -> None:
    round_number = sim.current_round + 1
    log.info("--- Round %d ---", round_number)
    sim.events = storage.load_events(sim.id)  # may have been injected by another process
    world_state = copy.deepcopy(sim.world_state)
    messages = _apply_round_effects(sim, world_state, round_number)
    due = due_events(sim.events, round_number, world_state)
    messages += [
        _message(round_number, None, event["definition"]["targets"], event_text(event["definition"]))
        for event in due
    ]
    storage.start_round(
        sim.id, round_number, [event["definition"]["id"] for event in due], messages, world_state
    )
    for event in due:
        event.update(status="TRIGGERED", triggered_round=round_number)
    sim.current_round, sim.turns, sim.round_done = round_number, [], False
    sim.world_state = world_state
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
            if agent.id in answered or agent.eliminated:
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
    agent_ids = [agent.id for agent in sim.agents if not agent.eliminated]
    schema = reply_schema(agent_ids)
    failure = None
    with ThreadPoolExecutor(max_parallel) as pool:
        futures = {}
        for agent in sim.agents:
            if agent.id not in answered and not agent.eliminated:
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
    acting = [agent for agent in sim.agents if agent.id in turns]
    start = (sim.current_round + step) % len(acting)
    for agent in acting[start:] + acting[:start]:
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
        rules = _rules_for(sim, agent.id)
        for action in proposal["actions"]:
            try:
                change = apply_action(world_state, action, rules)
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


def _rules_for(sim: Simulation, agent_id: str) -> dict[str, dict]:
    """The scenario's limits per field, as they apply to this agent."""
    rules = {}
    for rule in sim.scenario.get("field_rules", []):
        for owner in sim.agents:
            mine = "{agent}" in rule["field"] and owner.id == agent_id
            ops = rule.get("owner_ops" if mine else "other_ops", RULE_OPS)
            rules[_for_agent(rule["field"], owner.id)] = {**rule, "ops": ops}
    return rules


def apply_action(world_state: dict, action: dict, rules: dict[str, dict] | None = None) -> str:
    """Change world_state in place and describe the change. Raises ValueError to reject.

    Rules limit some fields. Numbers beyond a rule's limits are cut down, not rejected.
    """
    op, field, value = action["op"], action["field"], action["value"]
    rule = (rules or {}).get(field, {})
    parent, key = find_field(world_state, field)
    old = parent[key]
    is_number = isinstance(value, NUMBER) and not isinstance(value, bool)
    old_is_number = isinstance(old, NUMBER) and not isinstance(old, bool)

    rule_op = op
    if op == "increment":
        rule_op = "decrease" if is_number and value < 0 else "increase"
    if rule_op not in rule.get("ops", RULE_OPS):
        raise ValueError(f"you may not {rule_op} {field}")

    if op == "set":
        if isinstance(old, (dict, list)):
            raise ValueError(f"{field} cannot be replaced as a whole")
        if old is not None and type(old) is not type(value) and not (is_number and old_is_number):
            raise ValueError(f"{field} needs the same type of value as {old!r}")
        new = _limit(rule, old, value) if is_number and old_is_number else value
    elif op == "increment":
        if not (is_number and old_is_number):
            raise ValueError(f"{field} and the value must both be numbers")
        new = _limit(rule, old, round(old + value, 6))
        if value and new == old:
            raise ValueError(f"{field} is already at its limit of {old}")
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


def _limit(rule: dict, old, new):
    if "max_change" in rule:
        new = min(max(new, old - rule["max_change"]), old + rule["max_change"])
    if "min" in rule:
        new = max(new, rule["min"])
    if "max" in rule:
        new = min(new, rule["max"])
    return new
