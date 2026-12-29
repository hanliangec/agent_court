"""Running, recovery, events and actions, with a scripted LLM instead of Ollama."""

import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import httpx

from agent import SUMMARY_SCHEMA, parse_reply, parse_summary
from llm import LLMClient, LLMConfig, LLMError
from simulator import ConfigError, apply_action, inject_event, load_simulation, run_simulation
from storage import Storage, StorageError

LLM = {"base_url": "http://llm", "model": "m", "temperature": 0, "max_tokens": 100,
       "timeout_seconds": 5}
IDS = ["ann", "bob", "cat"]


def reply(content="hi", to=("all",), actions=(), notes="n"):
    return json.dumps(
        {"messages": [{"to": list(to), "content": content}], "actions": list(actions),
         "notes": notes}
    )


def action(op, field, value):
    return {"description": "do it", "op": op, "field": field, "value": value}


class FakeLLM:
    """Answers with script(agent_id, prompt), and records who was asked."""

    def __init__(self, script):
        self.script, self.calls, self.lock = script, [], threading.Lock()

    def __call__(self, config, prompt, schema):
        agent_id = prompt[0]["content"].split("agent id is ")[1].split(".")[0]
        with self.lock:
            self.calls.append((agent_id, prompt[1]["content"]))
        return self.script(agent_id, prompt)

    def asked(self):
        return sorted(agent_id for agent_id, _ in self.calls)


class SimulationCase(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.storages = []
        self.addCleanup(lambda: [storage.close() for storage in self.storages])
        self.storage = self.open()
        pause = mock.patch("simulator.time.sleep")  # do not wait between rounds
        pause.start()
        self.addCleanup(pause.stop)

    def open(self):
        self.storages.append(Storage(self.dir / "test.db"))
        return self.storages[-1]

    def reopen(self):
        self.storage.close()
        self.storage = self.open()

    def create(self, events=(), rounds=2, steps=1, world=None, llm=LLM):
        scenario = {
            "name": "S", "description": "D", "background": "B", "initial_conditions": [],
            "objectives": [], "rules": [], "world_state": world or {"cash": 5},
            "events": list(events), "settings": {"max_rounds": rounds, "steps_per_round": steps},
        }
        agent = {"role": "r", "personality": "p", "expertise": [], "knowledge": [], "goals": [],
                 "instructions": [], "llm": llm}
        self.storage.create_simulation("sim", scenario, {i: {**agent, "name": i} for i in IDS})

    def run_sim(self, llm, **options):
        return run_simulation(self.storage, "sim", llm, **options)


class RunTest(SimulationCase):
    def test_runs_to_completion_and_saves_everything(self):
        self.create(steps=2)
        llm = FakeLLM(lambda agent_id, prompt: reply(f"from {agent_id}"))
        sim = self.run_sim(llm)
        self.assertEqual((sim.status, sim.current_round), ("COMPLETED", 2))
        self.assertEqual(len(llm.calls), 3 * 2 * 2)
        self.assertEqual(sim.agents[0].state, {"notes": "n"})
        self.assertEqual(load_simulation(self.storage, "sim"), sim)

    def test_agents_in_a_step_see_the_same_state(self):
        self.create(rounds=1, steps=2)
        llm = FakeLLM(lambda a, p: reply("SAID", actions=[action("increment", "cash", 1)]))
        self.assertEqual(self.run_sim(llm).world_state, {"cash": 11})
        for _, prompt in llm.calls[:3]:
            self.assertNotIn("SAID", prompt)
            self.assertIn('"cash": 5', prompt)
        for _, prompt in llm.calls[3:]:
            self.assertEqual(prompt.count("SAID"), 3)
            self.assertIn('"cash": 8', prompt)

    def test_scarce_resource_goes_to_a_rotating_first_agent(self):
        self.create(world={"cash": 1, "won": []})
        take = [action("increment", "cash", -1)]
        sim = self.run_sim(FakeLLM(lambda a, p: reply(actions=take)))
        self.assertEqual(sim.world_state["cash"], 0)
        accepted = [m["content"] for m in sim.messages if "cash: 1 -> 0" in m["content"]]
        self.assertEqual(accepted, ["bob: do it (cash: 1 -> 0)"])  # round 1 starts at index 1
        rejected = [m["recipients"] for m in sim.messages if "rejected" in m["content"]]
        self.assertEqual(rejected, [["cat"], ["ann"], ["cat"], ["ann"], ["bob"]])

    def test_private_messages_stay_private(self):
        self.create()
        llm = FakeLLM(lambda a, p: reply(f"secret-{a}", to=["bob"] if a == "ann" else ["all"]))
        self.run_sim(llm)
        sees = {a for a, prompt in llm.calls[3:] if "secret-ann" in prompt}
        self.assertEqual(sees, {"ann", "bob"})

    def test_events(self):
        base = {"name": "E", "type": "t", "description": "d", "severity": "low"}
        condition = {"field": "cash", "op": "<=", "value": 4}
        self.create(rounds=3, events=[
            {**base, "id": "at2", "description": "AT2", "targets": ["ann"], "trigger": {"round": 2}},
            {**base, "id": "poor", "targets": "all", "trigger": {"condition": condition}},
            {**base, "id": "never", "targets": "all",
             "trigger": {"condition": {**condition, "field": "x.y"}}},
        ])
        spend = [action("increment", "cash", -1)]
        llm = FakeLLM(lambda a, p: reply(actions=spend if a == "ann" else []))
        sim = self.run_sim(llm)
        self.assertEqual(
            [(e["status"], e["triggered_round"]) for e in sim.events],
            [("TRIGGERED", 2), ("TRIGGERED", 2), ("PENDING", None)],
        )
        self.assertEqual({a for a, prompt in llm.calls if "AT2" in prompt}, {"ann"})
        self.assertEqual(sum("E (severity" in m["content"] for m in sim.messages), 2)

    def test_inject_event(self):
        events = self.dir / "events"
        events.mkdir()
        (events / "shark.json").write_text(json.dumps(
            {"name": "Shark", "type": "t", "description": "FIN", "severity": "high"}
        ))
        self.create(rounds=3)
        other = self.open()  # like a second terminal
        injected = []

        def script(agent_id, prompt):
            if agent_id == "ann" and not injected:  # in the middle of round 1
                injected.append(inject_event(other, self.dir, "sim", "shark"))
                injected.append(inject_event(other, self.dir, "sim", "shark", 3, ["bob"]))
            return reply()

        llm = FakeLLM(script)
        sim = self.run_sim(llm)
        self.assertEqual([e["definition"]["id"] for e in sim.events], ["shark", "shark_2"])
        self.assertEqual([e["triggered_round"] for e in sim.events], [2, 3])
        self.assertEqual({a for a, p in llm.calls[3:6] if "FIN" in p}, set(IDS))
        self.assertEqual({a for a, p in llm.calls[6:] if p.count("FIN") == 2}, {"bob"})
        with self.assertRaisesRegex(ConfigError, "no rounds left"):
            inject_event(other, self.dir, "sim", "shark")

    def test_inject_rejects_bad_input(self):
        self.create()
        for args, problem in [(("nope",), "file not found"), (("nope", 9), "between 1 and 2")]:
            with self.subTest(args), self.assertRaisesRegex(ConfigError, problem):
                inject_event(self.storage, self.dir, "sim", *args)

    def test_pause_and_resume(self):
        self.create()
        llm = FakeLLM(lambda a, p: reply())
        self.assertEqual(self.run_sim(llm, stop_after=1).status, "PAUSED")
        self.reopen()
        sim = self.run_sim(llm)
        self.assertEqual((sim.status, len(llm.calls)), ("COMPLETED", 6))
        self.reopen()
        self.run_sim(llm)  # already completed: asks nobody
        self.assertEqual(len(llm.calls), 6)

    def test_llm_failure_keeps_finished_proposals(self):
        self.create(rounds=1)

        def script(agent_id, prompt):
            if agent_id == "cat":
                raise LLMError("server down")
            return reply(actions=[action("increment", "cash", 1)])

        with self.assertRaisesRegex(LLMError, "server down"):
            self.run_sim(FakeLLM(script), max_parallel_agents=1)
        failed = load_simulation(self.storage, "sim")
        self.assertEqual((failed.status, failed.world_state), ("FAILED", {"cash": 5}))
        self.reopen()
        llm = FakeLLM(lambda a, p: reply(actions=[action("increment", "cash", 1)]))
        sim = self.run_sim(llm)
        self.assertEqual(llm.asked(), ["cat"])
        self.assertEqual((sim.status, sim.world_state), ("COMPLETED", {"cash": 8}))

    def test_crash_while_applying_does_not_repeat_turns(self):
        self.create(rounds=1)
        llm = FakeLLM(lambda a, p: reply(actions=[action("increment", "cash", 1)]))
        original, applied = self.storage.apply_turn, []

        def crash_on_second(*args):
            if applied:
                raise SystemExit  # like a killed process: the status stays RUNNING
            applied.append(1)
            original(*args)

        self.storage.apply_turn = crash_on_second
        with self.assertRaises(SystemExit):
            self.run_sim(llm)
        crashed = load_simulation(self.storage, "sim")
        self.assertEqual((crashed.status, crashed.world_state), ("RUNNING", {"cash": 6}))
        self.reopen()
        sim = self.run_sim(llm)
        self.assertEqual((sim.status, sim.world_state), ("COMPLETED", {"cash": 8}))
        self.assertEqual(len(llm.calls), 3)
        self.assertEqual(sum(m["sender_id"] is not None for m in sim.messages), 3)

    def test_keyboard_interrupt_pauses(self):
        self.create()

        def interrupt(*args):
            raise KeyboardInterrupt

        self.storage.save_proposal = interrupt
        self.assertEqual(self.run_sim(FakeLLM(lambda a, p: reply())).status, "PAUSED")

    def test_unusable_replies_skip_the_turn(self):
        self.create(rounds=1)
        llm = FakeLLM(lambda a, p: "{" if a == "bob" else reply())
        sim = self.run_sim(llm)
        self.assertEqual(sim.status, "COMPLETED")
        self.assertEqual(llm.asked().count("bob"), 3)
        self.assertNotIn("bob", [m["sender_id"] for m in sim.messages])

    def test_simulation_cannot_run_twice_at_once(self):
        self.create()
        self.storage.claim("sim")
        with self.assertRaisesRegex(StorageError, "already running"):
            run_simulation(self.open(), "sim", None)
        self.reopen()
        self.storage.claim("sim")  # closing released it

    def test_long_history_drops_the_oldest(self):
        self.create()
        sim = load_simulation(self.storage, "sim")
        history = [
            {"round": 1, "sender_id": "bob", "recipients": "all", "content": f"#{i} " + "x" * 1000}
            for i in range(100)
        ]
        prompt = sim.agents[0].build_prompt(sim.scenario, {}, sim.agents, history, 1, 0)
        self.assertLessEqual(sum(len(m["content"]) for m in prompt), 16384 * 3)
        self.assertIn("#99 ", prompt[1]["content"])
        self.assertNotIn("#0 ", prompt[1]["content"])


class SummaryTest(SimulationCase):
    SMALL = {**LLM, "num_ctx": 1500}  # room for about 4200 characters

    def run_long(self, summarize=None, rounds=12, **options):
        """Everyone says 300 characters each round; ann whispers to bob."""
        self.summary_prompts, self.prompts = [], []

        def chat(config, prompt, schema):
            agent_id = prompt[0]["content"].split("agent id is ")[1].split(".")[0]
            size = sum(len(m["content"]) for m in prompt)
            self.assertLessEqual(size, (1500 - 100) * 3 + 50)  # 50: titles
            if schema is SUMMARY_SCHEMA:
                self.summary_prompts.append((agent_id, prompt[1]["content"]))
                return summarize(agent_id) if summarize else json.dumps({"summary": f"SUM-{agent_id}"})
            self.prompts.append((agent_id, prompt[1]["content"]))
            return reply(f"from-{agent_id} " + "x" * 300, to=["bob"] if agent_id == "ann" else ["all"])

        self.create(rounds=rounds, llm=self.SMALL)
        return self.run_sim(chat, **options)

    def test_old_messages_are_summarized(self):
        sim = self.run_long()
        self.assertEqual(sim.status, "COMPLETED")
        self.assertEqual(len(sim.messages), 36)  # nothing is deleted
        for agent in sim.agents:
            self.assertEqual(agent.state["summary"], f"SUM-{agent.id}")
            self.assertEqual(agent.state["notes"], "n")
            last = [p for a, p in self.prompts if a == agent.id][-1]
            self.assertIn(f"SUM-{agent.id}", last)
            self.assertIn("[round 11]", last)
            self.assertNotIn("[round 1]", last)
            mine = [p for a, p in self.summary_prompts if a == agent.id]
            self.assertIn("(none)", mine[0])
            self.assertTrue(all(f"SUM-{agent.id}" in p for p in mine[1:]))
            # Every message is either summarized exactly once or still in the last prompt.
            for number in range(1, 12):
                line = f"[round {number}] bob"
                self.assertEqual(sum(p.count(line) for p in [*mine, last]), 1, line)
        # Not at every step: each time makes room for several rounds.
        self.assertLess(len(self.summary_prompts), 3 * 5)
        self.assertEqual(load_simulation(self.storage, "sim"), sim)

    def test_private_messages_stay_out_of_other_summaries(self):
        self.run_long()
        self.assertEqual({a for a, p in self.summary_prompts if "from-ann" in p}, {"ann", "bob"})

    def test_short_history_is_not_summarized(self):
        self.run_long(rounds=2)
        self.assertEqual(self.summary_prompts, [])

    def test_unusable_summary_does_not_stop_the_simulation(self):
        sim = self.run_long(lambda agent_id: "{")
        self.assertEqual(sim.status, "COMPLETED")
        self.assertNotIn("summary", sim.agents[0].state)
        self.assertIn("[round 11]", self.prompts[-1][1])

    def test_resuming_a_long_simulation_without_summaries(self):
        self.run_long(lambda agent_id: "", stop_after=11)
        self.reopen()
        self.summary_prompts, asked = [], []

        def chat(config, prompt, schema):
            self.assertLessEqual(sum(len(m["content"]) for m in prompt), (1500 - 100) * 3 + 50)
            if schema is SUMMARY_SCHEMA:
                asked.append(prompt[1]["content"])
                return json.dumps({"summary": "S"})
            return reply()

        sim = self.run_sim(chat)
        self.assertGreater(len(asked), 3)  # too long for one request per agent
        for number in range(1, 8):  # nothing was skipped
            self.assertEqual(sum(p.count(f"[round {number}] bob") for p in asked), 3)
        self.assertEqual(sim.status, "COMPLETED")

    def test_llm_failure_while_summarizing_can_be_resumed(self):
        def down(agent_id):
            raise LLMError("server down")

        with self.assertRaisesRegex(LLMError, "server down"):
            self.run_long(down)
        self.assertEqual(load_simulation(self.storage, "sim").status, "FAILED")
        self.reopen()
        chat = FakeLLM(lambda a, p: json.dumps({"summary": "S", **json.loads(reply())}))
        self.assertEqual(self.run_sim(chat).status, "COMPLETED")

    def test_bad_summaries(self):
        for text in ["", "{", "[]", "{}", '{"summary": " "}', '{"summary": 1}']:
            with self.subTest(text), self.assertRaises(ValueError):
                parse_summary(text)


class ActionTest(unittest.TestCase):
    def test_accepted(self):
        world = {"n": 1, "s": "a", "b": False, "list": ["x"], "deep": {"n": 2}}
        for args in [("set", "s", "b"), ("set", "b", True), ("set", "n", 1.5),
                     ("increment", "deep.n", -2), ("append", "list", "y"), ("remove", "list", "x")]:
            apply_action(world, action(*args))
        self.assertEqual(world, {"n": 1.5, "s": "b", "b": True, "list": ["y"], "deep": {"n": 0}})

    def test_rejected(self):
        for args in [("set", "new", 1), ("set", "n", "many"), ("set", "n", True), ("set", "b", 1),
                     ("set", "list", "z"), ("increment", "n", -2), ("increment", "s", 1),
                     ("append", "s", "z"), ("append", "list", "x"), ("remove", "list", "z"),
                     ("set", "n.deeper", 1)]:
            world = {"n": 1, "s": "a", "b": False, "list": ["x"]}
            with self.subTest(args), self.assertRaises(ValueError):
                apply_action(world, action(*args))
            self.assertEqual(world, {"n": 1, "s": "a", "b": False, "list": ["x"]})


class ReplyTest(unittest.TestCase):
    def test_bad_replies(self):
        nan = reply(actions=[action("increment", "cash", float("nan"))])
        for text in ["", "[]", "{}", reply(to=["zed"]), reply(to=[]), nan,
                     reply(actions=[{"op": "set"}]), reply(actions=[action("explode", "x", 1)])]:
            with self.subTest(text), self.assertRaises(ValueError):
                parse_reply(text, "ann", IDS)


class ClientTest(unittest.TestCase):
    CONFIG = LLMConfig(**LLM)

    def chat(self, handler, config=CONFIG):
        client = LLMClient(httpx.MockTransport(handler))
        self.addCleanup(client.close)
        return client.chat(config, [], {"type": "object"})

    def test_request(self):
        seen = []

        def handler(request):
            seen.append(request)
            return httpx.Response(200, json={"message": {"content": "ok"}})

        self.assertEqual(self.chat(handler), "ok")
        body = json.loads(seen[0].content)
        self.assertEqual(str(seen[0].url), "http://llm/api/chat")
        self.assertEqual((body["think"], body["options"]["num_ctx"]), (False, 16384))

    def test_retries_server_errors_only(self):
        for status, expected_calls in ((500, 2), (404, 1)):
            calls = []

            def handler(request):
                calls.append(1)
                if len(calls) == 1:
                    return httpx.Response(status, text="problem")
                return httpx.Response(200, json={"message": {"content": "ok"}})

            if status == 500:
                self.assertEqual(self.chat(handler), "ok")
            else:
                with self.assertRaisesRegex(LLMError, "404: problem"):
                    self.chat(handler)
            self.assertEqual(len(calls), expected_calls)

    def test_missing_api_key(self):
        config = LLMConfig(**LLM, api_key_env="SURELY_NOT_SET_KEY")
        with self.assertRaisesRegex(LLMError, "SURELY_NOT_SET_KEY is not set"):
            self.chat(None, config)


if __name__ == "__main__":
    unittest.main()
