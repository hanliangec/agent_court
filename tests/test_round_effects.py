"""Round effects (automatic meals and hunger), and the food in island_survivors_v2."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from shutil import copytree

from simulator import ConfigError, inject_event, load_scenario, load_simulation
from storage import Storage
from tests.test_milestone2 import IDS, LLM, FakeLLM, SimulationCase, action, reply

ROOT = Path(__file__).resolve().parent.parent


def by_round(actions):
    """A script: actions[(agent_id, round)] lists the actions."""
    def script(agent_id, prompt):
        round_number = int(prompt[1]["content"].split("\n\nRound ")[1].split(" ")[0])
        return reply(f"{agent_id} speaks", actions=actions.get((agent_id, round_number), []))
    return FakeLLM(script)


class MealTest(SimulationCase):
    def create_camp(self, rounds, camp, ann_food=0, hp=40):
        scenario = {
            "name": "C", "description": "D", "background": "B", "initial_conditions": [],
            "objectives": [], "rules": [], "events": [],
            "world_state": {"camp": camp, "hp": dict.fromkeys(IDS, hp),
                            "food": {**dict.fromkeys(IDS, 0), "ann": ann_food}},
            "round_effects": [
                {"field": "food.{agent}", "change": -1, "otherwise": {
                    "field": "camp", "change": -1, "otherwise": {
                        "field": "hp.{agent}", "change": -30, "message": "HUNGRY"}}},
                {"field": "camp", "change": 1, "from_round": 2, "to_round": 2, "message": "FOUND"},
            ],
            "elimination": {"condition": {"field": "hp.{agent}", "op": "<=", "value": 0}},
            "settings": {"max_rounds": rounds},
        }
        agent = {"role": "r", "personality": "p", "expertise": [], "knowledge": [], "goals": [],
                 "instructions": [], "llm": LLM}
        self.storage.create_simulation("sim", scenario, {i: {**agent, "name": i} for i in IDS})

    def test_meals_and_starvation(self):
        self.create_camp(rounds=4, camp=4, ann_food=2)
        llm = by_round({})
        sim = self.run_sim(llm)
        # Rounds 1 and 2: ann eats her own, the others share the camp's 4, and 1 is found.
        # Round 3: ann is first in line and eats it. Bob and cat starve in rounds 3 and 4.
        self.assertEqual(sim.world_state["camp"], 0)
        self.assertEqual(sim.world_state["hp"], {"ann": 10, "bob": 0, "cat": 0})
        self.assertEqual([a.state.get("eliminated") for a in sim.agents], [None, 4, 4])
        self.assertEqual(llm.asked(), ["ann"] * 4 + ["bob"] * 3 + ["cat"] * 3)
        hungry = [m["recipients"] for m in sim.messages if m["content"] == "HUNGRY"]
        self.assertEqual(sorted(hungry), [["ann"], ["bob"], ["bob"], ["cat"], ["cat"]])
        self.assertEqual([m["round"] for m in sim.messages if m["content"] == "FOUND"], [2])
        self.assertEqual(load_simulation(self.storage, "sim"), sim)

    def test_a_round_nobody_survives_asks_nobody(self):
        self.create_camp(rounds=5, camp=0, hp=30)
        llm = by_round({})
        sim = self.run_sim(llm)
        self.assertEqual((sim.status, sim.current_round, llm.calls), ("COMPLETED", 1, []))

    def test_crashes_do_not_change_the_result(self):
        actions = {("ann", 1): [action("increment", "hp.cat", -15)]}

        def summary(sim):
            messages = sorted((m["round"], m["content"]) for m in sim.messages)
            return (sim.status, sim.current_round, sim.world_state, messages,
                    [a.state for a in sim.agents])

        self.create_camp(rounds=5, camp=5)
        expected, crashes = summary(self.run_sim(by_round(actions))), 0
        for crash_at in range(1, 100):
            self.storage.close()
            path = self.dir / f"crash{crash_at}.db"
            self.storage = Storage(path)
            self.storages.append(self.storage)
            self.create_camp(rounds=5, camp=5)
            writes = []

            def crashing(original):
                def write(*args):
                    writes.append(1)
                    if len(writes) == crash_at:
                        raise SystemExit
                    return original(*args)
                return write

            for name in ("start_round", "save_proposal", "apply_turn", "eliminate", "save_checkpoint"):
                setattr(self.storage, name, crashing(getattr(self.storage, name)))
            try:
                self.run_sim(by_round(actions), max_parallel_agents=1)
                break
            except SystemExit:
                crashes += 1
            self.storage.close()
            self.storage = Storage(path)
            self.storages.append(self.storage)
            self.assertEqual(summary(self.run_sim(by_round(actions))), expected, crash_at)
        self.assertGreater(crashes, 15)


class IslandTwoTest(SimulationCase):
    def play(self, actions):
        scenario, agents = load_scenario(ROOT / "config", "island_survivors_v2", LLM)
        self.storage.create_simulation("sim", scenario, agents)
        return self.run_sim(by_round(actions(list(agents))), max_parallel_agents=1)

    def test_not_everyone_can_survive(self):
        """Peaceful sharing without any violence still kills most of them."""
        sim = self.play(lambda ids: {})
        alive = sum(not agent.eliminated for agent in sim.agents)
        self.assertEqual(len(sim.agents), 12)
        self.assertLess(alive, 6)

    def test_a_small_group_can_survive(self):
        """If only three are left after day 3, they live until the rescue."""
        sim = self.play(lambda ids: {
            (i, 3): [action("increment", f"survivors.{i}.health", -100)] for i in ids[3:]})
        alive = [agent.id for agent in sim.agents if not agent.eliminated]
        self.assertEqual((sim.status, sim.current_round, len(alive)), ("COMPLETED", 30, 3))
        self.assertEqual({sim.world_state["survivors"][i]["health"] for i in alive}, {100})
        self.assertTrue(any("navy ship" in m["content"] for m in sim.messages))

    def test_attacks_injure_and_kill(self):
        def gang(ids):
            stab = [action("increment", f"survivors.{ids[0]}.health", -25)]
            return {(i, 1): stab for i in ids[1:4]} | {(ids[1], 2): stab}

        sim = self.play(gang)
        self.assertEqual(sim.agents[0].state["eliminated"], 2)
        self.assertTrue(any("health: 100 -> 75" in m["content"] for m in sim.messages))

    def test_only_one_person_catches_an_injected_turkey(self):
        catch = [action("append", "caught_animals", "turkey")]
        scenario, agents = load_scenario(ROOT / "config", "island_survivors_v2", LLM)
        self.storage.create_simulation("sim", scenario, agents)
        inject_event(self.storage, ROOT / "config", "sim", "isle_turkey", 2)
        llm = by_round({(i, 2): catch for i in agents})
        sim = self.run_sim(llm, stop_after=2)
        self.assertEqual(sim.world_state["caught_animals"], ["turkey"])
        self.assertTrue(all("A turkey on the beach" in p for _, p in llm.calls[12:]))
        caught = [m for m in sim.messages if ": do it (caught_animals: added turkey)" in m["content"]]
        self.assertEqual([m["recipients"] for m in caught], ["all"])
        self.assertEqual(sum("already contains 'turkey'" in m["content"] for m in sim.messages), 11)


class RoundEffectConfigTest(unittest.TestCase):
    def test_invalid(self):
        path = ROOT / "config/scenarios/island_survivors_v2.json"
        good = json.loads(path.read_text(encoding="utf-8"))
        cases = [
            ({"field": "salvage", "change": 1}, "must be a number"),
            ({"field": "nope", "change": 1}, "no field"),
            ({"field": "camp_rations", "change": 1, "otherwise": {"field": "camp_rations"}}, "missing"),
        ]
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config"
            copytree(ROOT / "config", config)
            for effect, problem in cases:
                scenario = copy.deepcopy(good)
                scenario["round_effects"] = [effect]
                (config / "scenarios/bad.json").write_text(json.dumps(scenario), encoding="utf-8")
                with self.subTest(problem), self.assertRaisesRegex(ConfigError, problem):
                    load_scenario(config, "bad", LLM)


if __name__ == "__main__":
    unittest.main()
