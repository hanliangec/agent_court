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
- "notes": your private memory, replacing your previous notes. Older messages disappear from \
view, so keep what matters.
Everyone acts at the same moment. You see what the others do now in the next step.
Stay in character. Be brief, respond to what others said, and do not repeat what was already said."""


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
    def llm(self) -> LLMConfig:
        return LLMConfig(**self.config["llm"])

    def build_prompt(
        self, scenario: dict, world_state: dict, agents: list["Agent"], history: list[dict],
        round_number: int, step: int,
    ) -> list[dict]:
        names = {agent.id: agent.name for agent in agents}
        others = [f"{a.id}: {a.name}, {a.role}" for a in agents if a.id != self.id]
        settings = scenario["settings"]
        system = "\n\n".join(
            [
                f"You are {self.name}, {self.role}. Your agent id is {self.id}.\n"
                f"Personality: {self.config['personality']}",
                _section("Expertise", self.config["expertise"]),
                _section("What you know", self.config["knowledge"]),
                _section("Your own goals", self.config["goals"]),
                _section("How you behave", self.config["instructions"]),
                f"Scenario: {scenario['description']}\n{scenario['background']}",
                _section("Initial conditions", scenario["initial_conditions"]),
                _section("Shared objectives", scenario["objectives"]),
                _section("Rules", scenario["rules"]),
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
        tokens = self.llm.num_ctx - self.llm.max_tokens
        budget = tokens * CHARS_PER_TOKEN - len(system) - len(current)
        lines = []
        for message in reversed(history):  # newest first, until the space runs out
            line = self._history_line(message, names)
            if line is None:
                continue
            budget -= len(line) + 1
            if budget < 0:
                break
            lines.append(line)
        seen = "\n".join(reversed(lines)) or "(nothing yet)"
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": f"What happened so far:\n{seen}\n\n{current}"},
        ]

    def _history_line(self, message: dict, names: dict[str, str]) -> str | None:
        """Format a message, or return None if this agent may not see it."""
        sender, recipients = message["sender_id"], message["recipients"]
        if recipients != "all" and self.id not in recipients and self.id != sender:
            return None
        who = names[sender] if sender else "EVENT/RESULT"
        if sender and recipients != "all":
            who += f" (private to {', '.join(names[r] for r in recipients)})"
        return f"[round {message['round']}] {who}: {message['content']}"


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
