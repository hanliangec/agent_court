"""Run from the project folder with: python -m unittest"""

import json
import shutil
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path

from simulator import ConfigError, create_simulation, load_settings, load_simulation
from storage import Storage, StorageError

ROOT = Path(__file__).resolve().parent.parent
LLM = {
    "base_url": "http://default",
    "api_key_env": "DEFAULT_KEY",
    "model": "default-model",
    "temperature": 0.5,
    "max_tokens": 100,
    "timeout_seconds": 10,
}


class SimulationTest(unittest.TestCase):
    """Uses a boardroom scenario, to show the engine is not tied to the island."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.config = self.dir / "config"
        self.db_path = self.dir / "data" / "test.db"
        agent = {"name": "Ann", "role": "CEO", "personality": "Bold", "goals": ["Grow"]}
        self.write("agents/ann", agent)
        self.write("agents/bob", {**agent, "name": "Bob", "llm": {"model": "other-model"}})
        self.write(
            "events/leak",
            {"name": "Leak", "type": "crisis", "description": "Data leaked.", "severity": "high"},
        )
        self.scenario = {
            "name": "Boardroom",
            "description": "A merger vote.",
            "background": "Two firms may merge.",
            "objectives": ["Decide"],
            "world_state": {"cash": 5},
            "agents": ["bob", "ann"],
            "events": [{"event": "leak", "trigger": {"round": 2}}],
            "settings": {"max_rounds": 3},
        }
        self.write("scenarios/board", self.scenario)
        self.storage = Storage(self.db_path)
        self.addCleanup(lambda: self.storage.close())

    def write(self, name, data):
        path = self.config / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def create(self):
        return create_simulation(self.storage, self.config, "board", {"llm": LLM})

    def query(self, sql):
        with closing(sqlite3.connect(self.db_path)) as db, db:
            return db.execute(sql).fetchall()

    def assert_rejected(self, text, **changes):
        self.write("scenarios/board", {**self.scenario, **changes})
        with self.assertRaisesRegex(ConfigError, text):
            self.create()
        self.assertEqual(self.query("SELECT count(*) FROM simulations"), [(0,)])

    def test_create_initializes_everything(self):
        simulation = self.create()
        self.assertEqual((simulation.status, simulation.current_round), ("CREATED", 0))
        self.assertEqual(simulation.world_state, {"cash": 5})
        self.assertEqual([agent.id for agent in simulation.agents], ["bob", "ann"])
        self.assertEqual(simulation.agents[0].state, {})
        self.assertEqual(simulation.events[0]["status"], "PENDING")
        self.assertEqual(simulation.events[0]["definition"]["targets"], "all")

    def test_resume_needs_no_json_files(self):
        created = self.create()
        self.storage.close()
        shutil.rmtree(self.config)
        self.storage = Storage(self.db_path)
        self.assertEqual(load_simulation(self.storage, created.id), created)

    def test_simulations_are_independent(self):
        first = self.create()
        self.query("UPDATE world_states SET state = '{\"cash\": 0}'")
        self.write("scenarios/board", {**self.scenario, "name": "Changed"})
        second = self.create()
        first = load_simulation(self.storage, first.id)
        self.assertNotEqual(first.id, second.id)
        self.assertEqual((first.scenario["name"], first.world_state), ("Boardroom", {"cash": 0}))
        self.assertEqual((second.scenario["name"], second.world_state), ("Changed", {"cash": 5}))
        # Runtime changes leave the snapshot alone.
        self.assertEqual(first.scenario["world_state"], {"cash": 5})

    def test_snapshots_are_immutable(self):
        self.create()
        for table in ("scenario_snapshots", "agent_snapshots"):
            with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable"):
                self.query(f"UPDATE {table} SET config = '{{}}'")

    def test_failed_creation_leaves_nothing_behind(self):
        agents = {"ann": {"bad": object()}}  # fails after the first inserts
        scenario = {"name": "x", "world_state": {}, "events": []}
        with self.assertRaises(TypeError):
            self.storage.create_simulation("id", scenario, agents)
        self.assertEqual(self.query("SELECT count(*) FROM simulations"), [(0,)])
        self.create()  # the connection is still usable

    def test_llm_overrides(self):
        bob, ann = self.create().agents
        self.assertEqual((bob.llm.model, bob.llm.api_key_env), ("other-model", "DEFAULT_KEY"))
        self.assertEqual(ann.llm.model, "default-model")

    def test_default_key_is_not_used_for_another_server(self):
        agent = json.loads((self.config / "agents/bob.json").read_text())
        self.write("agents/bob", {**agent, "llm": {"base_url": "http://other"}})
        self.assertIsNone(self.create().agents[0].llm.api_key_env)

    def test_event_used_twice(self):
        events = [
            {"event": "leak", "trigger": {"round": 1}},
            {"event": "leak", "id": "leak_2", "targets": ["ann"], "trigger": {"round": 2}},
        ]
        self.write("scenarios/board", {**self.scenario, "events": events})
        ids = [event["definition"]["id"] for event in self.create().events]
        self.assertEqual(ids, ["leak", "leak_2"])

    def test_events_with_the_same_id(self):
        event = {"event": "leak", "trigger": {"round": 1}}
        self.assert_rejected("share an id", events=[event, event])

    def test_invalid_scenarios(self):
        leak = {"event": "leak"}
        self.assert_rejected("unknown rulez", rulez=[])
        self.assert_rejected("agents must be list", agents="ann")
        self.assert_rejected("max_rounds must be integer", settings={"max_rounds": True})
        self.assert_rejected("max_rounds must be 1", settings={"max_rounds": 0})
        self.assert_rejected("listed twice", agents=["ann", "ann"])
        self.assert_rejected("file not found", agents=["nobody"])
        self.assert_rejected("invalid id", agents=["../settings"])
        self.assert_rejected("needs a trigger", events=[leak])
        self.assert_rejected("either round or condition", events=[{**leak, "trigger": {}}])
        self.assert_rejected(
            "not in this scenario", events=[{**leak, "trigger": {"round": 1}, "targets": ["zed"]}]
        )
        bad_op = {"condition": {"field": "cash", "op": "is", "value": 1}}
        self.assert_rejected("op must be one of", events=[{**leak, "trigger": bad_op}])

    def test_missing_field_and_broken_json(self):
        del self.scenario["objectives"]
        self.assert_rejected("missing objectives")
        (self.config / "scenarios/board.json").write_text("{")
        with self.assertRaisesRegex(ConfigError, "invalid JSON"):
            self.create()

    def test_unknown_simulation(self):
        with self.assertRaisesRegex(StorageError, "not found"):
            load_simulation(self.storage, "nope")

    def test_database_mode_and_version_check(self):
        self.assertEqual(self.query("PRAGMA journal_mode"), [("wal",)])
        self.storage.close()
        self.query("PRAGMA user_version = 99")
        with self.assertRaisesRegex(StorageError, "schema version 99"):
            Storage(self.db_path)

    def test_parallel_writes(self):
        errors = []

        def work():
            try:
                for _ in range(5):
                    self.create()
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=work) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(self.query("SELECT count(*) FROM simulations"), [(40,)])

    def test_bundled_configuration_is_valid(self):
        settings = load_settings(ROOT / "config" / "settings.json")
        simulation = create_simulation(
            self.storage, ROOT / "config", settings["default_scenario"], settings
        )
        self.assertEqual(len(simulation.agents), 10)


if __name__ == "__main__":
    unittest.main()
