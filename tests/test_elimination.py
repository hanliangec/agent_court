"""Elimination, early end and field rules, which scenarios opt into."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from shutil import copytree

from agent import SUMMARY_SCHEMA
from monitor import agent_progress
from simulator import ConfigError, apply_action, inject_event, load_scenario, load_simulation
from storage import Storage
from tests.test_milestone1 import LLM as DEFAULT_LLM
from tests.test_milestone1 import ROOT
from tests.test_milestone2 import IDS, LLM, FakeLLM, SimulationCase, action, reply

ARENA = {
    "elimination": {"condition": {"field": "hp.{agent}", "op": "<=", "value": 0},
                    "announcement": "{name} is gone."},
    "field_rules": [{"field": "hp.{agent}", "owner_ops": [], "other_ops": ["decrease"], "min": 0,
                     "max_change": 10}],
}


def hit(target, amount=-10):
    return action("increment", f"hp.{target}", amount)


class ArenaTest(SimulationCase):
    def create_arena(self, hp=10, rounds=5, steps=1, left=1):
        scenario = {
            "name": "A", "description": "D", "background": "B", "initial_conditions": [],
            "objectives": [], "rules": [], "world_state": {"hp": dict.fromkeys(IDS, hp)},
            "events": [], **ARENA,
            "settings": {"max_rounds": rounds, "steps_per_round": steps,
                         "end_when_agents_left": left},
        }
        agent = {"role": "r", "personality": "p", "expertise": [], "knowledge": [], "goals": [],
                 "instructions": [], "llm": LLM}
        self.storage.create_simulation("sim", scenario, {i: {**agent, "name": i} for i in IDS})

    def test_eliminated_agents_stop_and_the_last_one_ends_it(self):
        self.create_arena()
        # Round 1: ann takes out bob. Round 2: cat takes out ann.
        moves = {("ann", 1): [hit("bob")], ("cat", 2): [hit("ann")]}
        calls = []

        def script(agent_id, prompt):
            round_number = int(prompt[1]["content"].split("\n\nRound ")[1].split(" ")[0])
            calls.append((round_number, agent_id))
            return reply(actions=moves.get((agent_id, round_number), []))

        llm = FakeLLM(script)
        sim = self.run_sim(llm)
        self.assertEqual((sim.status, sim.current_round), ("COMPLETED", 2))
        self.assertEqual(sorted(calls), [(1, "ann"), (1, "bob"), (1, "cat"), (2, "ann"), (2, "cat")])
        self.assertEqual([a.state.get("eliminated") for a in sim.agents], [2, 1, None])
        announced = [m["content"] for m in sim.messages if "gone" in m["content"]]
        self.assertEqual(announced, ["bob is gone.", "ann is gone."])
        self.assertEqual(load_simulation(self.storage, "sim"), sim)
        with self.assertRaisesRegex(ConfigError, "already ended"):
            inject_event(self.storage, self.dir, "sim", "x")
        self.reopen()
        self.run_sim(llm)  # already completed: asks nobody
        self.assertEqual(len(calls), 5)

    def test_agents_can_take_each_other_out(self):
        self.create_arena()
        target = {"ann": "bob", "bob": "cat", "cat": "ann"}
        sim = self.run_sim(FakeLLM(lambda a, p: reply(actions=[hit(target[a])])))
        self.assertEqual((sim.status, sim.current_round), ("COMPLETED", 1))
        self.assertTrue(all(agent.eliminated for agent in sim.agents))

    def test_ends_in_the_middle_of_a_round(self):
        self.create_arena(steps=3)
        llm = FakeLLM(lambda a, p: reply(actions=[hit("bob"), hit("cat")] if a == "ann" else []))
        self.assertEqual(self.run_sim(llm).status, "COMPLETED")
        self.assertEqual(len(llm.calls), 3)

    def test_eliminated_agents_cannot_be_addressed(self):
        self.create_arena(rounds=2)
        schemas = []

        def chat(config, prompt, schema):
            self.assertIsNot(schema, SUMMARY_SCHEMA)
            schemas.append(json.dumps(schema))
            if len(schemas) > 3:
                self.assertIn("bob: bob, r (eliminated)", prompt[0]["content"])
            return reply(actions=[hit("bob")] if "agent id is ann" in prompt[0]["content"] else [])

        self.run_sim(chat)
        self.assertEqual(["bob" in schema for schema in schemas], [True] * 3 + [False] * 2)

    def test_crashes_do_not_change_the_result(self):
        """Stop at every single database write, resume, and compare with an undisturbed run."""
        target = {"ann": "bob", "bob": "ann", "cat": "ann"}
        script = lambda a, p: reply(a, actions=[hit(target[a], -5)])  # noqa: E731

        def summary(sim):
            messages = sorted((m["round"], m["content"]) for m in sim.messages)
            return sim.status, sim.current_round, sim.world_state, messages, [
                a.state for a in sim.agents]

        self.create_arena(hp=20, steps=2)
        expected, crashes = summary(self.run_sim(FakeLLM(script))), 0
        names = ("start_round", "save_proposal", "apply_turn", "eliminate", "save_checkpoint")
        for crash_at in range(1, 100):
            self.storage.close()
            self.storage = Storage(self.dir / f"crash{crash_at}.db")
            self.storages.append(self.storage)
            self.create_arena(hp=20, steps=2)
            writes = []

            def crashing(original):
                def write(*args):
                    writes.append(1)
                    if len(writes) == crash_at:
                        raise SystemExit
                    return original(*args)
                return write

            for name in names:
                setattr(self.storage, name, crashing(getattr(self.storage, name)))
            try:
                self.run_sim(FakeLLM(script), max_parallel_agents=1)
                break  # there are no more writes to crash at
            except SystemExit:
                crashes += 1
            self.storage.close()
            self.storage = Storage(self.dir / f"crash{crash_at}.db")
            self.storages.append(self.storage)
            self.assertEqual(summary(self.run_sim(FakeLLM(script))), expected, crash_at)
        self.assertGreater(crashes, 10)


class FieldRuleTest(unittest.TestCase):
    def apply(self, change, **rule):
        world = {"n": 25, "list": ["x"]}
        apply_action(world, change, {change["field"]: rule})
        return world["n"]

    def test_limits_cut_numbers(self):
        self.assertEqual(self.apply(action("increment", "n", -40), min=0), 0)
        self.assertEqual(self.apply(action("increment", "n", 40), max=50), 50)
        self.assertEqual(self.apply(action("increment", "n", -40), min=0, max_change=10), 15)
        self.assertEqual(self.apply(action("set", "n", 0), max_change=10), 15)

    def test_rejections(self):
        for change, rule in [
            (action("increment", "n", 1), {"ops": ["decrease"]}),
            (action("set", "n", 1), {"ops": ["decrease"]}),
            (action("append", "list", "y"), {"ops": ["remove"]}),
            (action("increment", "n", -1), {"min": 25}),
            (action("increment", "n", -40), {}),  # without a rule it is still "not enough"
        ]:
            with self.subTest(change), self.assertRaises(ValueError):
                self.apply(change, **rule)


class ArenaConfigTest(unittest.TestCase):
    def load(self, name):
        return load_scenario(ROOT / "config", name, DEFAULT_LLM)

    def test_bundled_scenarios(self):
        scenario, agents = self.load("arena_games")
        self.assertEqual((len(agents), len(scenario["field_rules"])), (6, 4))
        scenario, agents = self.load("island_survivors_v2")
        self.assertEqual((len(agents), scenario["settings"]["max_rounds"]), (12, 30))
        for name in ("island_survivors", "island_game"):  # these do not opt in
            scenario, _ = self.load(name)
            self.assertFalse({"elimination", "field_rules"} & scenario.keys())

    def test_invalid(self):
        good = json.loads((ROOT / "config/scenarios/arena_games.json").read_text(encoding="utf-8"))

        def change(path, value):
            scenario = copy.deepcopy(good)
            *parents, key = path
            target = scenario
            for name in parents:
                target = target[name]
            target[key] = value
            return scenario

        condition = good["elimination"]["condition"]
        no_elimination = {k: v for k, v in good.items() if k != "elimination"}
        cases = [
            (no_elimination, "needs an elimination"),
            (change(["settings", "end_when_agents_left"], 6), "below the number"),
            (change(["elimination", "condition"], {**condition, "field": "supplies"}), "must contain"),
            (change(["elimination", "condition"], {**condition, "field": "x.{agent}"}), "no field"),
            (change(["elimination", "condition"], {**condition, "value": 100}), "out from the start"),
            (change(["field_rules"], [{"field": "supplies"}]), "does not limit"),
            (change(["field_rules"], [{"field": "supplies", "owner_ops": []}]), "owner_ops needs"),
            (change(["field_rules"], [{"field": "supplies", "other_ops": ["eat"]}]), "ops must be"),
            (change(["field_rules"], [{"field": "nope", "min": 0}]), "no field"),
            (change(["field_rules"], [{"field": "supplies", "min": 2, "max": 1}]), "min must not"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config"
            copytree(ROOT / "config", config)
            for scenario, problem in cases:
                (config / "scenarios/bad.json").write_text(json.dumps(scenario), encoding="utf-8")
                with self.subTest(problem), self.assertRaisesRegex(ConfigError, problem):
                    load_scenario(config, "bad", DEFAULT_LLM)


class MonitorTest(unittest.TestCase):
    def test_eliminated_agents_are_not_waited_for(self):
        sim = {
            "round_done": False, "scenario": {"settings": {"max_rounds": 2, "steps_per_round": 2}},
            "agents": [{"id": "ann", "state": {}}, {"id": "bob", "state": {"eliminated": 1}}],
            "turns": [{"agent_id": "ann", "status": "APPLIED", "step": 0},
                      {"agent_id": "ann", "status": "PROPOSED", "step": 1}],
        }
        self.assertEqual(agent_progress(sim), {"ann": "answered", "bob": "out"})


if __name__ == "__main__":
    unittest.main()
