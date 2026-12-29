"""Centralized SQLite persistence. No other module may touch the database."""

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
BUSY_TIMEOUT_MS = 5000

SCHEMA = f"""
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS simulations (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'CREATED'
                  CHECK (status IN ('CREATED', 'RUNNING', 'PAUSED', 'COMPLETED', 'FAILED')),
    current_round INTEGER NOT NULL DEFAULT 0,
    error         TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

-- Immutable configuration ---------------------------------------------------

CREATE TABLE IF NOT EXISTS scenario_snapshots (
    simulation_id TEXT PRIMARY KEY REFERENCES simulations(id),
    config        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_snapshots (
    simulation_id TEXT NOT NULL REFERENCES simulations(id),
    agent_id      TEXT NOT NULL,
    position      INTEGER NOT NULL,  -- order in the scenario
    config        TEXT NOT NULL,
    PRIMARY KEY (simulation_id, agent_id)
);

CREATE TRIGGER IF NOT EXISTS scenario_snapshots_immutable
BEFORE UPDATE ON scenario_snapshots
BEGIN SELECT RAISE(ABORT, 'scenario snapshots are immutable'); END;

CREATE TRIGGER IF NOT EXISTS agent_snapshots_immutable
BEFORE UPDATE ON agent_snapshots
BEGIN SELECT RAISE(ABORT, 'agent snapshots are immutable'); END;

-- Runtime state -------------------------------------------------------------

CREATE TABLE IF NOT EXISTS world_states (
    simulation_id TEXT PRIMARY KEY REFERENCES simulations(id),
    state         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_states (
    simulation_id TEXT NOT NULL,
    agent_id      TEXT NOT NULL,
    state         TEXT NOT NULL,
    PRIMARY KEY (simulation_id, agent_id),
    FOREIGN KEY (simulation_id, agent_id) REFERENCES agent_snapshots(simulation_id, agent_id)
);

CREATE TABLE IF NOT EXISTS events (
    simulation_id   TEXT NOT NULL REFERENCES simulations(id),
    event_id        TEXT NOT NULL,
    definition      TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'PENDING'
                    CHECK (status IN ('PENDING', 'TRIGGERED', 'CANCELLED')),
    triggered_round INTEGER,
    PRIMARY KEY (simulation_id, event_id)
);

-- One row per agent turn. PROPOSED: the LLM reply is saved but not applied.
-- APPLIED: its messages and actions were committed in the same transaction.
CREATE TABLE IF NOT EXISTS turns (
    id            INTEGER PRIMARY KEY,
    simulation_id TEXT NOT NULL,
    round         INTEGER NOT NULL,
    step          INTEGER NOT NULL DEFAULT 0,  -- several exchanges within a round
    agent_id      TEXT NOT NULL,
    status        TEXT NOT NULL CHECK (status IN ('PROPOSED', 'APPLIED')),
    proposal      TEXT NOT NULL,
    result        TEXT,
    UNIQUE (simulation_id, round, step, agent_id),
    FOREIGN KEY (simulation_id, agent_id) REFERENCES agent_snapshots(simulation_id, agent_id)
);

CREATE TABLE IF NOT EXISTS messages (
    id            INTEGER PRIMARY KEY,
    simulation_id TEXT NOT NULL REFERENCES simulations(id),
    turn_id       INTEGER REFERENCES turns(id),  -- NULL for engine messages
    round         INTEGER NOT NULL,
    sender_id     TEXT,                          -- NULL for engine messages
    recipients    TEXT NOT NULL,                 -- JSON: "all" or a list of agent ids
    content       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_round ON messages (simulation_id, round);

CREATE TABLE IF NOT EXISTS checkpoints (
    simulation_id TEXT NOT NULL REFERENCES simulations(id),
    round         INTEGER NOT NULL,
    state         TEXT NOT NULL,  -- JSON: world, agent and event state at the end of the round
    created_at    TEXT NOT NULL,
    PRIMARY KEY (simulation_id, round)
);

PRAGMA user_version = {SCHEMA_VERSION};
COMMIT;
"""


class StorageError(Exception):
    pass


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Storage:
    """One shared connection. The lock makes concurrent callers take turns."""

    def __init__(self, path: Path, read_only: bool = False):
        self._path = path
        self._claims: list[sqlite3.Connection] = []
        if not read_only:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # isolation_level=None: transactions are opened explicitly in _transaction().
        target = f"{path.resolve().as_uri()}?mode={'ro' if read_only else 'rwc'}"
        self._db = sqlite3.connect(target, uri=True, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
            if not read_only:
                self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA foreign_keys = ON")
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and not read_only:
                self._db.executescript(SCHEMA)
            elif version != SCHEMA_VERSION:
                raise StorageError(
                    f"{path} has schema version {version}, expected {SCHEMA_VERSION}"
                )
        except BaseException:
            self._db.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._db.close()
            for claim in self._claims:
                claim.close()

    def claim(self, simulation_id: str) -> None:
        """Stop other processes from running this simulation until close().

        Holds a lock on a small separate file, not on the main database. The
        operating system releases it even if this process crashes.
        """
        lock = sqlite3.connect(
            f"{self._path}.{simulation_id}.lock", timeout=0, isolation_level=None,
            check_same_thread=False,
        )
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            lock.close()
            raise StorageError(
                f"simulation {simulation_id} is already running elsewhere ({error})"
            ) from error
        self._claims.append(lock)

    @contextmanager
    def _transaction(self, mode: str = "IMMEDIATE"):
        """Commit on success, roll back on any error. Never wait for an LLM in here."""
        with self._lock:
            self._db.execute(f"BEGIN {mode}")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                if self._db.in_transaction:
                    self._db.execute("ROLLBACK")
                raise

    def create_simulation(
        self, simulation_id: str, scenario: dict, agents: dict[str, dict]
    ) -> None:
        """Save the snapshots and the initial runtime state, all or nothing."""
        now = _now()
        with self._transaction() as db:
            db.execute(
                "INSERT INTO simulations (id, name, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (simulation_id, scenario["name"], now, now),
            )
            db.execute(
                "INSERT INTO scenario_snapshots VALUES (?, ?)", (simulation_id, _dump(scenario))
            )
            db.execute(
                "INSERT INTO world_states VALUES (?, ?)",
                (simulation_id, _dump(scenario["world_state"])),
            )
            for position, (agent_id, config) in enumerate(agents.items()):
                db.execute(
                    "INSERT INTO agent_snapshots VALUES (?, ?, ?, ?)",
                    (simulation_id, agent_id, position, _dump(config)),
                )
                db.execute(
                    "INSERT INTO agent_states VALUES (?, ?, ?)", (simulation_id, agent_id, "{}")
                )
            for event in scenario["events"]:
                db.execute(
                    "INSERT INTO events (simulation_id, event_id, definition) VALUES (?, ?, ?)",
                    (simulation_id, event["id"], _dump(event)),
                )

    def load_simulation(self, simulation_id: str) -> dict:
        """Read everything about one simulation from a single consistent view."""
        with self._transaction("DEFERRED") as db:
            row = db.execute(
                """SELECT s.*, c.config AS scenario, w.state AS world_state
                   FROM simulations s
                   JOIN scenario_snapshots c ON c.simulation_id = s.id
                   JOIN world_states w ON w.simulation_id = s.id
                   WHERE s.id = ?""",
                (simulation_id,),
            ).fetchone()
            if row is None:
                raise StorageError(f"simulation not found: {simulation_id}")
            agents = db.execute(
                """SELECT agent_id, config, state
                   FROM agent_snapshots JOIN agent_states USING (simulation_id, agent_id)
                   WHERE simulation_id = ? ORDER BY position""",
                (simulation_id,),
            ).fetchall()
            events = self._read_events(db, simulation_id)
            messages = db.execute(
                """SELECT round, sender_id, recipients, content
                   FROM messages WHERE simulation_id = ? ORDER BY id""",
                (simulation_id,),
            ).fetchall()
            turns = db.execute(
                """SELECT id, step, agent_id, status, proposal
                   FROM turns WHERE simulation_id = ? AND round = ? ORDER BY id""",
                (simulation_id, row["current_round"]),
            ).fetchall()
            checkpoint = db.execute(
                "SELECT 1 FROM checkpoints WHERE simulation_id = ? AND round = ?",
                (simulation_id, row["current_round"]),
            ).fetchone()
        return {
            "id": row["id"],
            "status": row["status"],
            "current_round": row["current_round"],
            "scenario": json.loads(row["scenario"]),
            "world_state": json.loads(row["world_state"]),
            "agents": [
                {
                    "id": a["agent_id"],
                    "config": json.loads(a["config"]),
                    "state": json.loads(a["state"]),
                }
                for a in agents
            ],
            "events": events,
            "messages": [{**dict(m), "recipients": json.loads(m["recipients"])} for m in messages],
            "turns": [{**dict(t), "proposal": json.loads(t["proposal"])} for t in turns],
            "round_done": row["current_round"] == 0 or checkpoint is not None,
        }

    def list_simulations(self) -> list[dict]:
        """All simulations, the most recently active first."""
        with self._transaction("DEFERRED") as db:
            rows = db.execute(
                """SELECT id, name, status, current_round FROM simulations
                   ORDER BY updated_at DESC, rowid DESC"""
            )
            return [dict(row) for row in rows]

    def load_feed(self, simulation_id: str) -> list[dict]:
        """All messages, with the agent whose turn caused them (None for events)."""
        with self._transaction("DEFERRED") as db:
            rows = db.execute(
                """SELECT m.round, t.step, t.agent_id, m.sender_id, m.recipients, m.content
                   FROM messages m LEFT JOIN turns t ON t.id = m.turn_id
                   WHERE m.simulation_id = ? ORDER BY m.id""",
                (simulation_id,),
            )
            return [{**dict(row), "recipients": json.loads(row["recipients"])} for row in rows]

    def load_events(self, simulation_id: str) -> list[dict]:
        with self._transaction("DEFERRED") as db:
            return self._read_events(db, simulation_id)

    def add_event(self, simulation_id: str, event: dict) -> None:
        with self._transaction() as db:
            db.execute(
                "INSERT INTO events (simulation_id, event_id, definition) VALUES (?, ?, ?)",
                (simulation_id, event["id"], _dump(event)),
            )

    @staticmethod
    def _read_events(db, simulation_id: str) -> list[dict]:
        rows = db.execute(
            """SELECT definition, status, triggered_round
               FROM events WHERE simulation_id = ? ORDER BY rowid""",
            (simulation_id,),
        )
        return [{**dict(row), "definition": json.loads(row["definition"])} for row in rows]

    def set_status(self, simulation_id: str, status: str, error: str | None = None) -> None:
        with self._transaction() as db:
            db.execute(
                "UPDATE simulations SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                (status, error, _now(), simulation_id),
            )

    def start_round(
        self, simulation_id: str, round_number: int, event_ids: list[str], messages: list[dict],
        world_state: dict,
    ) -> None:
        """Advance to a round, apply its effects and trigger its events."""
        with self._transaction() as db:
            db.execute(
                "UPDATE simulations SET current_round = ?, updated_at = ? WHERE id = ?",
                (round_number, _now(), simulation_id),
            )
            db.execute(
                "UPDATE world_states SET state = ? WHERE simulation_id = ?",
                (_dump(world_state), simulation_id),
            )
            db.executemany(
                """UPDATE events SET status = 'TRIGGERED', triggered_round = ?
                   WHERE simulation_id = ? AND event_id = ?""",
                [(round_number, simulation_id, event_id) for event_id in event_ids],
            )
            self._insert_messages(db, simulation_id, None, messages)

    def save_proposal(
        self, simulation_id: str, round_number: int, step: int, agent_id: str, proposal: dict
    ) -> int:
        """Record what an agent wants to do, before applying it. Returns the turn id."""
        with self._transaction() as db:
            return db.execute(
                """INSERT INTO turns (simulation_id, round, step, agent_id, status, proposal)
                   VALUES (?, ?, ?, ?, 'PROPOSED', ?)""",
                (simulation_id, round_number, step, agent_id, _dump(proposal)),
            ).lastrowid

    def apply_turn(
        self, simulation_id: str, turn_id: int, agent_id: str, result: dict,
        messages: list[dict], world_state: dict, agent_state: dict,
    ) -> None:
        """Commit all effects of a turn together with marking it APPLIED."""
        with self._transaction() as db:
            updated = db.execute(
                "UPDATE turns SET status = 'APPLIED', result = ? WHERE id = ? AND status = 'PROPOSED'",
                (_dump(result), turn_id),
            ).rowcount
            if updated != 1:
                raise StorageError(f"turn {turn_id} was already applied")
            db.execute(
                "UPDATE world_states SET state = ? WHERE simulation_id = ?",
                (_dump(world_state), simulation_id),
            )
            db.execute(
                "UPDATE agent_states SET state = ? WHERE simulation_id = ? AND agent_id = ?",
                (_dump(agent_state), simulation_id, agent_id),
            )
            self._insert_messages(db, simulation_id, turn_id, messages)

    def save_agent_state(self, simulation_id: str, agent_id: str, state: dict) -> None:
        with self._transaction() as db:
            db.execute(
                "UPDATE agent_states SET state = ? WHERE simulation_id = ? AND agent_id = ?",
                (_dump(state), simulation_id, agent_id),
            )

    def eliminate(self, simulation_id: str, states: dict[str, dict], messages: list[dict]) -> None:
        """Save the states of agents that are out, together with the announcements."""
        with self._transaction() as db:
            db.executemany(
                "UPDATE agent_states SET state = ? WHERE simulation_id = ? AND agent_id = ?",
                [(_dump(state), simulation_id, agent_id) for agent_id, state in states.items()],
            )
            self._insert_messages(db, simulation_id, None, messages)

    def save_checkpoint(self, simulation_id: str, round_number: int, state: dict) -> None:
        """Mark a round as finished."""
        with self._transaction() as db:
            db.execute(
                "INSERT INTO checkpoints VALUES (?, ?, ?, ?)",
                (simulation_id, round_number, _dump(state), _now()),
            )

    @staticmethod
    def _insert_messages(db, simulation_id: str, turn_id: int | None, messages: list[dict]) -> None:
        db.executemany(
            """INSERT INTO messages
               (simulation_id, turn_id, round, sender_id, recipients, content, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [
                (simulation_id, turn_id, m["round"], m["sender_id"], _dump(m["recipients"]),
                 m["content"], _now())
                for m in messages
            ],
        )
