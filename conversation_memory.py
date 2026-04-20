#!/usr/bin/env python
# -*- coding: utf-8 -*-

from dataclasses import dataclass, field
from typing import Dict, List
from config import settings


@dataclass
class Turn:
    user_query: str
    answer: str
    topic: str = ""
    intent: str = ""


@dataclass
class ConversationMemory:
    turns: List[Turn] = field(default_factory=list)
    current_topic: str = ""
    current_intent: str = ""

    def add_turn(self, user_query: str, answer: str, topic: str = "", intent: str = ""):
        self.turns.append(Turn(
            user_query=user_query,
            answer=answer,
            topic=topic,
            intent=intent,
        ))
        self.current_topic = topic or self.current_topic
        self.current_intent = intent or self.current_intent

        if len(self.turns) > settings.max_turns_memory:
            self.turns = self.turns[-settings.max_turns_memory:]

    def get_recent_context(self, max_turns: int = 3) -> List[Dict[str, str]]:
        recent = self.turns[-max_turns:]
        messages = []
        for t in recent:
            messages.append({"role": "user", "content": t.user_query})
            messages.append({"role": "assistant", "content": t.answer})
        return messages

    def summary_text(self) -> str:
        if not self.turns:
            return ""
        lines = []
        for t in self.turns[-3:]:
            lines.append(f"用户：{t.user_query}")
            lines.append(f"系统：{t.answer[:120]}")
        return "\n".join(lines)
