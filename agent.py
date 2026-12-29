"""Agent representation and behaviour: builds the prompt and reads the reply.

Agents only propose. The simulator decides what is accepted.
"""

import json
from dataclasses import dataclass

from llm import LLMConfig

ACTION_OPS = ("set", "increment", "append", "remove")
CHARS_PER_TOKEN = 3  # cautious estimate: Ollama silently cuts prompts that are too long

INSTRUCTIONS = """\
Reply with JSON containing:
- "messages": what you say now. "to" is ["all"] or a list of agent ids for a private message. \
Leave the list empty if you have nothing new to say.
- "actions": changes you make to the world state, at most 2. If what you do changes none of the \
listed fields (talking, inspecting, planning), leave this empty and say it in a message instead.
  "description" says what you physically do. "field" is an existing world state field; use dots \
for nested fields. "op" is one of:
  set (replace a value with one of the same type), increment (add a number, negative to use \
something up), append (add an item to a list), remove (take an item out of a list).
  Only claim results one person could realistically achieve in this step.
- "notes": your private memory, replacing your previous notes. Older messages get summarized, \
so keep the exact details that matter.
Everyone acts at the same moment. You see what the others do now in the next step.
Stay in character. Be brief, respond to what others said, and do not repeat what was already said."""

SUMMARY_INSTRUCTIONS = """\
Your memory of older events is being condensed. Merge the previous summary and the older messages \
into one new summary, written from your point of view. It replaces both, so anything you leave out \
is forgotten.
Keep: decisions and agreements, promises, who did what, discoveries, conflicts and how people \
relate to each other, open questions and unfinished plans. Give round numbers for important events. \
Say when something was told in private, and to whom.
Leave out: small talk, repetition, and details that no longer matter. Do not invent anything.
Reply with JSON containing "summary": plain text of at most {words} words."""

SUMMARY_SCHEMA = {
    "type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]
}


@dataclass
class Agent:
    id: str
    config: dict  # immutable snapshot, never modified after creation
    state: dict   # runtime state

    @property
    def name(self) -> str:
        return self.config["name"]

    @property
    def role(self) -> str:
        return self.config["role"]

    @property
    def eliminated(self) -> bool:
        return "eliminated" in self.state  # the round in which it happened

    @property
    def llm(self) -> LLMConfig:
        return LLMConfig(**self.config["llm"])

    @property
    def _prompt_space(self) -> int:
        """Characters that fit in a prompt, leaving room for the reply."""
        return (self.llm.num_ctx - self.llm.max_tokens) * CHARS_PER_TOKEN

    @property
    def _identity(self) -> str:
        return (
            f"You are {self.name}, {self.role}. Your agent id is {self.id}.\n"
            f"Personality: {self.config['personality']}"
        )

    def build_prompt(
        self, scenario: dict, world_state: dict, agents: list["Agent"], history: list[dict],
        round_number: int, step: int,
    ) -> list[dict]:
        system, earlier, current = fixed = self._fixed_parts(
            scenario, world_state, agents, round_number, step
        )
        space = self._prompt_space - sum(map(len, fixed))
        lines = [line for _, line in self._recent_lines(agents, history)]
        # Normally everything fits. If summarizing failed, the oldest lines are left out.
        title = "What happened since then" if earlier else "What happened so far"
        seen = "\n".join(_newest(lines, space)) or "(nothing yet)"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": f"{earlier}{title}:\n{seen}\n\n{current}"},
        ]

    def lines_to_summarize(
        self, scenario: dict, world_state: dict, agents: list["Agent"], history: list[dict],
        round_number: int, step: int,
    ) -> list[tuple[int, str]]:
        """Return the oldest messages if the history no longer fits in the prompt, else nothing.

        Leaves the newest half of the space as it is, so this is not needed again right away.
        Each line comes with its position in the history, counting from 1.
        """
        fixed = self._fixed_parts(scenario, world_state, agents, round_number, step)
        space = self._prompt_space - sum(map(len, fixed))
        numbered = self._recent_lines(agents, history)
        lines = [line for _, line in numbered]
        if space <= 0 or len(_newest(lines, space)) == len(lines):
            return []
        return numbered[: len(lines) - len(_newest(lines, space // 2))]

    def summary_prompt(self, summary: str, lines: list[str]) -> tuple[list[dict], int]:
        """Ask to merge the oldest lines into the summary. Also return how many lines fitted."""
        words = max(self.llm.max_tokens // 4, 20)  # well below max_tokens, or the JSON is cut off
        system = "\n\n".join(
            [
                self._identity,
                _section("Your own goals", self.config["goals"]),
                SUMMARY_INSTRUCTIONS.format(words=words),
            ]
        )
        start = f"Previous summary:\n{summary or '(none)'}\n\nOlder messages:\n"
        space = max(self._prompt_space - len(system) - len(start), 0)
        count, used = 0, 0
        for line in lines:
            used += len(line) + 1
            if used > space:
                break
            count += 1
        count = max(count, 1)  # always make progress, even if one line has to be cut
        older = "\n".join(lines[:count])[:space]
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": start + older},
        ], count

    def _fixed_parts(
        self, scenario: dict, world_state: dict, agents: list["Agent"], round_number: int, step: int
    ) -> tuple[str, str, str]:
        """The system prompt, and what goes before and after the messages in the user prompt."""
        others = [
            f"{a.id}: {a.name}, {a.role}{' (eliminated)' if a.eliminated else ''}"
            for a in agents if a.id != self.id
        ]
        limits = [_limit_text(rule) for rule in scenario.get("field_rules", [])]
        settings = scenario["settings"]
        system = "\n\n".join(
            [
                self._identity,
                _section("Expertise", self.config["expertise"]),
                _section("What you know", self.config["knowledge"]),
                _section("Your own goals", self.config["goals"]),
                _section("How you behave", self.config["instructions"]),
                f"Scenario: {scenario['description']}\n{scenario['background']}",
                _section("Initial conditions", scenario["initial_conditions"]),
                _section("Shared objectives", scenario["objectives"]),
                _section("Rules", scenario["rules"]),
                *([_section("Limits on changing the world state", limits)] if limits else []),
                _section("Others", others),
                INSTRUCTIONS,
            ]
        )
        current = (
            f"Your notes: {self.state.get('notes') or '(none)'}\n\n"
            f"World state:\n{json.dumps(world_state, ensure_ascii=False, indent=1)}\n\n"
            f"Round {round_number} of {settings['max_rounds']}, "
            f"step {step + 1} of {settings.get('steps_per_round', 1)}. What do you do?"
        )
        summary = self.state.get("summary")
        earlier = f"Summary of older events:\n{summary}\n\n" if summary else ""
        return system, earlier, current

    def _recent_lines(self, agents: list["Agent"], history: list[dict]) -> list[tuple[int, str]]:
        """What this agent saw since its summary, with positions in the history from 1."""
        names = {agent.id: agent.name for agent in agents}
        done = self.state.get("summarized", 0)
        lines = [
            (position, self._history_line(message, names))
            for position, message in enumerate(history[done:], done + 1)
        ]
        return [(position, line) for position, line in lines if line is not None]

    def _history_line(self, message: dict, names: dict[str, str]) -> str | None:
        """Format a message, or return None if this agent may not see it."""
        sender, recipients = message["sender_id"], message["recipients"]
        if recipients != "all" and self.id not in recipients and self.id != sender:
            return None
        who = names[sender] if sender else "EVENT/RESULT"
        if sender and recipients != "all":
            who += f" (private to {', '.join(names[r] for r in recipients)})"
        return f"[round {message['round']}] {who}: {message['content']}"


def _newest(lines: list[str], space: int) -> list[str]:
    """The last lines that fit in this many characters."""
    start = len(lines)
    while start > 0 and len(lines[start - 1]) + 1 <= space:
        start -= 1
        space -= len(lines[start]) + 1
    return lines[start:]


def _limit_text(rule: dict) -> str:
    """Describe one of the scenario's field_rules."""
    def ops(names):
        return ", ".join(names) or "nothing"

    parts = []
    if "owner_ops" in rule:
        parts.append(f"that agent may only: {ops(rule['owner_ops'])}")
    if "other_ops" in rule:
        who = "others" if "{agent}" in rule["field"] else "everyone"
        parts.append(f"{who} may only: {ops(rule['other_ops'])}")
    parts += [
        f"{label} {rule[key]}"
        for key, label in (("min", "never below"), ("max", "never above"),
                           ("max_change", "changes per action by at most"))
        if key in rule
    ]
    return f"{rule['field'].replace('{agent}', '<agent id>')}: {'; '.join(parts)}"


def _section(title: str, items: list[str]) -> str:
    return f"{title}:\n" + ("\n".join(f"- {item}" for item in items) or "- (none)")


def reply_schema(agent_ids: list[str]) -> dict:
    text = {"type": "string"}
    message = {
        "to": {"type": "array", "items": {"enum": ["all", *agent_ids]}, "minItems": 1},
        "content": text,
    }
    action = {
        "description": text,
        "op": {"enum": list(ACTION_OPS)},
        "field": text,
        "value": {"anyOf": [text, {"type": "number"}, {"type": "boolean"}]},
    }

    def items(properties, limit):
        item = {"type": "object", "properties": properties, "required": list(properties)}
        return {"type": "array", "items": item, "maxItems": limit}

    return {
        "type": "object",
        "properties": {"messages": items(message, 2), "actions": items(action, 2), "notes": text},
        "required": ["messages", "actions", "notes"],
    }


def _reject_constant(name: str):
    raise ValueError(f"{name} is not allowed")


def parse_summary(text: str) -> str:
    """Raises ValueError if the summary is unusable."""
    if not text.strip():
        raise ValueError("empty reply (max_tokens may be too low, especially with think on)")
    reply = json.loads(text)
    summary = reply.get("summary") if isinstance(reply, dict) else None
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("reply needs a summary")
    return summary.strip()


def parse_reply(text: str, sender_id: str, agent_ids: list[str]) -> dict:
    """Check the reply's structure. Raises ValueError if it is unusable."""
    if not text.strip():
        raise ValueError("empty reply (max_tokens may be too low, especially with think on)")
    reply = json.loads(text, parse_constant=_reject_constant)
    if not isinstance(reply, dict):
        raise ValueError("reply is not an object")
    messages, actions, notes = (reply.get(key) for key in ("messages", "actions", "notes"))
    if not (isinstance(messages, list) and isinstance(actions, list) and isinstance(notes, str)):
        raise ValueError("reply needs messages, actions and notes")

    clean_messages = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("a message needs text content")
        to = message.get("to")
        if not isinstance(to, list) or not to:
            raise ValueError("a message needs recipients")
        unknown = [r for r in to if r != "all" and r not in agent_ids]
        if unknown:
            raise ValueError(f"unknown recipients: {unknown}")
        recipients = "all" if "all" in to else [r for r in agent_ids if r in to and r != sender_id]
        if message["content"].strip() and recipients:
            clean_messages.append({"to": recipients, "content": message["content"].strip()})

    for action in actions:
        if not isinstance(action, dict) or not (
            isinstance(action.get("description"), str)
            and isinstance(action.get("field"), str)
            and action.get("op") in ACTION_OPS
            and isinstance(action.get("value"), (str, int, float))
        ):
            raise ValueError(f"invalid action: {action}")
    return {"messages": clean_messages, "actions": actions, "notes": notes}
