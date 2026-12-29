"""A window that shows a simulation live. It only reads the database.

python monitor.py          show the most recently active simulation
python monitor.py ID       show a specific simulation
"""

import json
import sqlite3
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from simulator import ConfigError, load_settings
from storage import Storage, StorageError

ROOT = Path(__file__).resolve().parent
REFRESH_MS = 1000
EVERYONE = "everyone"  # row id in the agent list; agent rows are "agent:<id>"

COLOURS = {
    "round": {"foreground": "#666666", "font": ("Segoe UI", 10, "bold")},
    "speech": {"foreground": "#1a1a1a"},
    "private": {"foreground": "#7b3fa0"},
    "action": {"foreground": "#1b7a3d"},
    "event": {"foreground": "#b45309", "font": ("Segoe UI", 10, "bold")},
    "rejected": {"foreground": "#b3261e"},
    "pending": {"foreground": "#8a8a8a", "font": ("Segoe UI", 10, "italic")},
}


# --- What to show (no Tkinter here, so it is easy to test) -------------------


def current_step(sim: dict) -> int:
    """The first step of the current round that is not completely applied."""
    steps = sim["scenario"]["settings"].get("steps_per_round", 1)
    for step in range(steps):
        applied = {
            t["agent_id"] for t in sim["turns"] if t["step"] == step and t["status"] == "APPLIED"
        }
        if any(a["id"] not in applied and "eliminated" not in a["state"] for a in sim["agents"]):
            return step
    return steps - 1


def agent_progress(sim: dict) -> dict[str, str]:
    """What each agent is doing in the current step."""
    out = {agent["id"]: "out" for agent in sim["agents"] if "eliminated" in agent["state"]}
    if sim["round_done"]:
        return {agent["id"]: "" for agent in sim["agents"]} | out
    step = current_step(sim)
    turns = {turn["agent_id"]: turn["status"] for turn in sim["turns"] if turn["step"] == step}
    labels = {"PROPOSED": "answered", "APPLIED": "done"}
    return {
        agent["id"]: labels.get(turns.get(agent["id"]), "waiting") for agent in sim["agents"]
    } | out


def feed_lines(sim: dict, feed: list[dict], agent_id: str | None = None) -> list[tuple[str, str]]:
    """Return (kind, text) lines, for everyone or for one agent.

    One agent's view has what they said and did, and private messages sent to them.
    Answers that are saved but not applied yet come last.
    """
    names = {agent["id"]: agent["config"]["name"] for agent in sim["agents"]}
    lines, last_round = [], None

    def add(round_number, kind, text):
        nonlocal last_round
        if round_number != last_round:
            lines.append(("round", f"Round {round_number}"))
            last_round = round_number
        lines.append((kind, text))

    def recipients_text(recipients):
        return ", ".join(names[r] for r in recipients)

    for item in feed:
        sender, to = item["sender_id"], item["recipients"]
        private_to_agent = sender and to != "all" and agent_id in to
        if agent_id and item["agent_id"] != agent_id and not private_to_agent:
            continue
        if sender and to == "all":
            add(item["round"], "speech", f"{names[sender]}: {item['content']}")
        elif sender:
            text = f"{names[sender]} to {recipients_text(to)} (private): {item['content']}"
            add(item["round"], "private", text)
        elif item["agent_id"] is None:
            target = "" if to == "all" else f" (only {recipients_text(to)})"
            add(item["round"], "event", f"EVENT{target}: {item['content']}")
        elif to == "all":
            add(item["round"], "action", item["content"])
        else:  # the engine only answers an agent privately to reject an action
            add(item["round"], "rejected", f"{names[item['agent_id']]}: {item['content']}")

    for turn in sim["turns"]:
        if turn["status"] != "PROPOSED" or agent_id not in (None, turn["agent_id"]):
            continue
        name, proposal = names[turn["agent_id"]], turn["proposal"]
        for message in proposal["messages"]:
            to = message["to"]
            private = "" if to == "all" else f" to {recipients_text(to)} (private)"
            add(sim["current_round"], "pending", f"{name}{private}: {message['content']}")
        for action in proposal["actions"]:
            add(sim["current_round"], "pending", f"{name} wants to: {action['description']}")
        if not proposal["messages"] and not proposal["actions"]:
            add(sim["current_round"], "pending", f"{name}: (nothing)")
    return lines


def state_lines(sim: dict) -> list[tuple[str, str]]:
    lines = [("round", "Events")]
    for event in sim["events"]:
        definition, trigger = event["definition"], event["definition"]["trigger"]
        if event["status"] == "TRIGGERED":
            lines.append(("event", f"{definition['name']}: round {event['triggered_round']}"))
        elif "round" in trigger:
            when = f"due in round {trigger['round']}"
            lines.append(("pending", f"{definition['name']}: {when}"))
        else:
            c = trigger["condition"]
            when = f"when {c['field']} {c['op']} {c['value']}"
            lines.append(("pending", f"{definition['name']}: {when}"))
    lines.append(("round", "\nWorld state"))
    for key, value in sim["world_state"].items():
        if isinstance(value, list):
            lines.append(("speech", f"{key}:"))
            lines += [("speech", f"   - {item}") for item in value]
        elif isinstance(value, dict):
            lines.append(("speech", f"{key}:"))
            lines += [
                ("speech", f"   {name}: {json.dumps(item, ensure_ascii=False)}")
                for name, item in value.items()
            ]
        else:
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            lines.append(("speech", f"{key}: {text}"))
    return lines


# --- Window -----------------------------------------------------------------


class Monitor(tk.Tk):
    def __init__(self, db_path: Path, simulation_id: str | None = None):
        super().__init__()
        self.title("Simulation monitor")
        self.geometry("1280x760")
        self.minsize(900, 500)
        self.db_path = db_path
        self.simulation_id = simulation_id
        self.storage: Storage | None = None
        self.choices: list[dict] = []
        self.sim: dict | None = None
        self.feed: list[dict] = []
        self._build()
        self.refresh()

    def _build(self) -> None:
        ttk.Style(self).configure("Treeview", rowheight=26, font=("Segoe UI", 10))
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Simulation").pack(side="left")
        self.picker = ttk.Combobox(top, state="readonly", width=80)
        self.picker.pack(side="left", padx=8)
        self.picker.bind("<<ComboboxSelected>>", self._pick_simulation)
        ttk.Button(top, text="Copy ID", command=self._copy_id).pack(side="left")
        self.status = ttk.Label(top, font=("Segoe UI", 11, "bold"))
        self.status.pack(side="left", padx=8)

        panes = ttk.PanedWindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        left = ttk.Frame(panes)
        self.agents = ttk.Treeview(left, columns=("progress",), selectmode="browse")
        self.agents.heading("#0", text="Agent")
        self.agents.heading("progress", text="This step")
        self.agents.column("#0", width=160)
        self.agents.column("progress", width=80, stretch=False)
        self.agents.pack(fill="both", expand=True)
        self.agents.bind("<<TreeviewSelect>>", lambda _: self._show_feed())
        ttk.Label(left, text="Private notes", padding=(0, 8, 0, 2)).pack(anchor="w")
        self.notes = self._text(left, height=10, width=32)
        panes.add(left, weight=1)
        middle, right = ttk.Frame(panes), ttk.Frame(panes)
        self.feed_text = self._text(middle, width=80)
        panes.add(middle, weight=4)
        self.state_text = self._text(right, width=36)
        panes.add(right, weight=1)

    def _text(self, parent, **options) -> tk.Text:
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        text = tk.Text(
            frame, wrap="word", state="disabled", font=("Segoe UI", 10), padx=8, pady=6,
            background="white", relief="flat", **options,
        )
        bar = ttk.Scrollbar(frame, command=text.yview)
        text.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        for kind, style in COLOURS.items():
            text.tag_configure(kind, spacing3=5, **style)
        return text

    def refresh(self) -> None:
        try:
            self._load()
        except (sqlite3.Error, StorageError) as error:
            self.status.configure(text=f"Waiting for data: {error}")
        self.after(REFRESH_MS, self.refresh)

    def _load(self) -> None:
        if self.storage is None:
            self.storage = Storage(self.db_path, read_only=True)
        choices = self.storage.list_simulations()
        if not choices:
            self.status.configure(text="No simulations yet")
            return
        if self.simulation_id is None:
            self.simulation_id = choices[0]["id"]
        if choices != self.choices:
            self.choices = choices
            self.picker["values"] = [
                f"{c['name']}  |  {c['status']}  |  round {c['current_round']}  |  {c['id']}"
                for c in choices
            ]
            ids = [c["id"] for c in choices]
            if self.simulation_id in ids:
                self.picker.current(ids.index(self.simulation_id))
        sim = self.storage.load_simulation(self.simulation_id)
        feed = self.storage.load_feed(self.simulation_id)
        if (sim, feed) == (self.sim, self.feed):
            return  # nothing new, so leave the window (and any selected text) alone
        new_simulation = self.sim is None or self.sim["id"] != sim["id"]
        self.sim, self.feed = sim, feed
        self._show_status()
        self._show_agents(new_simulation)
        self._show_feed()
        _fill(self.state_text, state_lines(sim), keep_position=not new_simulation)

    def _pick_simulation(self, _event) -> None:
        self.simulation_id = self.choices[self.picker.current()]["id"]
        self.picker.selection_clear()
        try:
            self._load()
        except (sqlite3.Error, StorageError) as error:
            self.status.configure(text=str(error))

    def _copy_id(self) -> None:
        if self.simulation_id:
            self.clipboard_clear()
            self.clipboard_append(self.simulation_id)

    def _show_status(self) -> None:
        settings = self.sim["scenario"]["settings"]
        text = f"{self.sim['status']}   Round {self.sim['current_round']} of {settings['max_rounds']}"
        if not self.sim["round_done"]:
            text += f"   Step {current_step(self.sim) + 1} of {settings.get('steps_per_round', 1)}"
        self.status.configure(text=text)

    def _show_agents(self, rebuild: bool) -> None:
        if rebuild:
            self.agents.delete(*self.agents.get_children())
            self.agents.insert("", "end", EVERYONE, text="Everyone")
            for agent in self.sim["agents"]:
                self.agents.insert("", "end", f"agent:{agent['id']}", text=agent["config"]["name"])
            self.agents.selection_set(EVERYONE)
        for agent_id, progress in agent_progress(self.sim).items():
            self.agents.set(f"agent:{agent_id}", "progress", progress)

    def _show_feed(self) -> None:
        selected = self.agents.selection()
        row = selected[0] if selected else EVERYONE
        agent_id = None if row == EVERYONE else row.removeprefix("agent:")
        if agent_id is None:
            notes = "Select an agent to see their notes."
        else:
            state = next(a["state"] for a in self.sim["agents"] if a["id"] == agent_id)
            notes = state.get("notes") or "(none)"
        _fill(self.notes, [("speech", notes)])
        view = (self.sim["id"], agent_id)
        same_view = view == getattr(self, "_view", None)
        self._view = view
        # Follow new messages, unless the user has scrolled up to read.
        follow = not same_view or self.feed_text.yview()[1] >= 0.999
        _fill(self.feed_text, feed_lines(self.sim, self.feed, agent_id))
        if follow:
            self.feed_text.see("end")

    def destroy(self) -> None:
        if self.storage:
            self.storage.close()
        super().destroy()


def _fill(widget: tk.Text, lines: list[tuple[str, str]], keep_position: bool = True) -> None:
    top_line = widget.index("@0,0") if keep_position else "1.0"
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    for kind, text in lines:
        widget.insert("end", text + "\n", kind)
    widget.configure(state="disabled")
    widget.yview(top_line)


def main() -> None:
    if len(sys.argv) > 2 or sys.argv[1:] in (["-h"], ["--help"]):
        sys.exit(__doc__)
    try:
        settings = load_settings(ROOT / "config" / "settings.json")
    except ConfigError as error:
        sys.exit(str(error))
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled displays
    Monitor(ROOT / settings["database_path"], *sys.argv[1:]).mainloop()


if __name__ == "__main__":
    main()
