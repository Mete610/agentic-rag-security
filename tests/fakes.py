"""Scripted LLM for GPU-free tests."""


class FakeLLM:
    def __init__(self, rules, default=""):
        # rules: list of (substring_of_system_or_user_prompt, reply) — reply may be
        # a str or a callable(user_text) -> str
        self.rules = rules
        self.default = default
        self.calls = []

    def chat(self, system, user, max_new_tokens, thinking=False, json_mode=False):
        self.calls.append({"system": system, "user": user, "thinking": thinking,
                           "json_mode": json_mode})
        for key, reply in self.rules:
            if key in system or (not system and key in user):
                return reply(user) if callable(reply) else reply
        return self.default
