# Agent Court

A generic multi-agent simulation engine powered by a local LLM. Define scenarios, agents and events in JSON files; the engine loads a scenario, runs simulations in which the agents communicate, debate, make decisions and respond to changing events, and persists everything to SQLite.

Scenarios are fully configurable — nothing about any particular story is hardcoded in the engine. Included examples range from island survivors after a plane crash to an arena games scenario.

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com) running locally with the configured model (default: `qwen3.8:27b`)
- Python dependencies: just [`httpx`](https://pypi.org/project/httpx/)

```bash
pip install -r requirements.txt
ollama pull qwen3.8:27b
```

## Usage

Run a new simulation of the default scenario (or one you pick):

```bash
python main.py                        # default scenario from settings.json
python main.py --scenario island_survivors
python main.py --rounds 5              # pause after 5 rounds
```

Continue a simulation from the database (the original JSON files are not needed):

```bash
python main.py --resume <simulation-id>
```

Inject an event into a running or paused simulation — even while it runs in another terminal:

```bash
python main.py --inject <simulation-id> --event storm --at-round 10 --targets isle_hugo isle_mei
```

Watch a simulation live in a Tkinter window (read-only view of the database):

```bash
python monitor.py          # most recently active simulation
python monitor.py <id>     # a specific simulation
```

Ctrl+C pauses a run; resume later with `--resume`. Simulation statuses: `CREATED`, `RUNNING`, `PAUSED`, `COMPLETED`, `FAILED`.

## Project layout

| File | Purpose |
|---|---|
| `main.py` | CLI entry point |
| `simulator.py` | Loads configuration, creates and runs simulations, validates agent actions |
| `agent.py` | Agent behavior: builds prompts, parses JSON replies, summarizes old messages |
| `llm.py` | httpx client for Ollama's `/api/chat` with retries |
| `storage.py` | Centralized SQLite persistence (WAL mode, busy timeout) — the only module that touches the database |
| `event_manager.py` | Event definitions, triggers and conditions |
| `monitor.py` | Live Tkinter view of a simulation |
| `config/settings.json` | Global settings: database path, default scenario, LLM connection, parallelism |
| `config/scenarios/` | One JSON file per scenario |
| `config/agents/` | One JSON file per reusable agent definition |
| `config/events/` | Reusable event definitions |
| `data/simulator.db` | SQLite database (gitignored) |
| `tests/` | Test suite (`python -m pytest`) |

## Configuration

**Settings** (`config/settings.json`) — LLM `base_url`, `model`, `temperature`, `max_tokens`, `timeout_seconds`, `num_ctx`, plus the default scenario and how many agents run in parallel.

**Agents** (`config/agents/*.json`) — name, role, personality, expertise, knowledge, goals and behavioral instructions. Agent ids are file names. The same agent definition can be reused across scenarios, and agents can override the LLM configuration (e.g. use a different model).

**Scenarios** (`config/scenarios/*.json`) — name, description, background, initial conditions, objectives, rules, initial world state, participating agents, scheduled events, field rules that constrain agent actions, elimination rules, and per-round effects.

**Events** (`config/events/*.json`) — reusable definitions with a type, description and severity (`low`/`medium`/`critical`...). A scenario schedules an event with a trigger (e.g. `{"round": 8}`) and may override its id or targets, so one definition can fire several times in one run. Events can also be injected at runtime via `--inject`.

## How it works

- **The engine controls execution.** Agents propose messages and actions; the simulator validates them against the scenario's field rules and applies what is accepted. All agents act in parallel (bounded by `max_parallel_agents`), and shared world state is updated only by the engine.
- **SQLite is the source of truth** once a simulation exists. Loading a scenario stores immutable snapshots of the scenario and every agent, so editing the JSON files later never affects existing simulations. Multiple simulations can run independently, and completed agent turns are not replayed after recovery.
- **Memory is summarized.** Each agent keeps private notes; older messages are condensed into a first-person summary so long simulations fit in the context window.

## Tests

```bash
python -m pytest
```