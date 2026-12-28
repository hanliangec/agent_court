"""What the monitor shows, and that it cannot write. The window itself is not opened."""

import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path

from monitor import agent_progress, current_step, feed_lines, state_lines
from storage import Storage


def turn(agent_id, status, step=0, messages=(), actions=()):
    proposal = {"messages": list(messages), "actions": list(actions), "notes": ""}
    return {"agent_id": agent_id, "status": status, "step": step, "proposal": proposal}


def simulation(turns=(), round_done=False):
    return {
        "current_round": 2, "round_done": round_done, "turns": list(turns),
        "scenario": {"settings": {"max_rounds": 3, "steps_per_round": 2}},
        "agents": [{"id": i, "config": {"name": i.title()}, "state": {}} for i in ("ann", "bob")],
        "world_state": {"cash": 5, "items": ["rope"]},
        "events": [
            {"definition": {"name": "Storm", "trigger": {"round": 1}}, "status": "TRIGGERED",
             "triggered_round": 1},
            {"definition": {"name": "Ship", "trigger": {"round": 3}}, "status": "PENDING",
             "triggered_round": None},
        ],
    }


def message(content, agent_id=None, sender_id=None, recipients="all"):
    return {"round": 1, "step": 0, "agent_id": agent_id, "sender_id": sender_id,
            "recipients": recipients, "content": content}


FEED = [
    message("storm"),
    message("hello", "ann", "ann"),
    message("psst", "ann", "ann", ["bob"]),
    message("Ann: builds", "ann"),
    message("rejected", "bob", None, ["bob"]),
]


class ViewTest(unittest.TestCase):
    def test_progress(self):
        sim = simulation([turn("ann", "PROPOSED")])
        self.assertEqual(agent_progress(sim), {"ann": "answered", "bob": "waiting"})
        sim = simulation([turn("ann", "APPLIED"), turn("bob", "APPLIED"), turn("bob", "PROPOSED", 1)])
        self.assertEqual(current_step(sim), 1)
        self.assertEqual(agent_progress(sim), {"ann": "waiting", "bob": "answered"})
        self.assertEqual(agent_progress(simulation(round_done=True)), {"ann": "", "bob": ""})

    def test_feed_kinds(self):
        kinds = [kind for kind, _ in feed_lines(simulation(), FEED)]
        self.assertEqual(kinds, ["round", "event", "speech", "private", "action", "rejected"])

    def test_feed_for_one_agent(self):
        lines = [text for _, text in feed_lines(simulation(), FEED, "bob")]
        self.assertEqual(lines, ["Round 1", "Ann to Bob (private): psst", "Bob: rejected"])

    def test_unapplied_answers_are_shown(self):
        answer = turn("ann", "PROPOSED", messages=[{"to": "all", "content": "new"}],
                      actions=[{"description": "dig"}])
        lines = feed_lines(simulation([answer, turn("bob", "PROPOSED")]), [])
        self.assertEqual(lines, [("round", "Round 2"), ("pending", "Ann: new"),
                                 ("pending", "Ann wants to: dig"), ("pending", "Bob: (nothing)")])

    def test_state(self):
        lines = [text for _, text in state_lines(simulation())]
        self.assertIn("cash: 5", lines)
        self.assertIn("Storm: round 1", lines)
        self.assertIn("Ship: due in round 3", lines)


class ReadOnlyTest(unittest.TestCase):
    def test_read_only_storage(self):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        path = folder / "with space" / "test.db"
        with self.assertRaises(sqlite3.OperationalError):
            Storage(path, read_only=True)
        self.assertFalse(path.parent.exists())
        writer = Storage(path)
        self.addCleanup(writer.close)
        reader = Storage(path, read_only=True)
        self.addCleanup(reader.close)
        writer.create_simulation("sim", {"name": "S", "world_state": {}, "events": []}, {"a": {}})
        self.assertEqual(reader.list_simulations()[0]["id"], "sim")
        self.assertEqual(reader.load_feed("sim"), [])
        with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
            reader.set_status("sim", "FAILED")


if __name__ == "__main__":
    unittest.main()
