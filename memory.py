class ConversationMemory:
    """Maintains a bounded sliding window of conversation items for stateless API calls."""

    def __init__(self, max_items: int = 12):
        # I bound the history length so long sessions never exceed the model's
        # context window or inflate per-turn token latency.
        self.max_items = max_items
        self.history: list[dict] = []

    def add_user_message(self, text: str):
        self.history.append({"role": "user", "content": text})
        self._trim()

    def add_assistant_message(self, text: str):
        self.history.append({"role": "assistant", "content": text})
        self._trim()

    def add_raw_item(self, item: dict):
        """Stores structured Responses API items such as function_call and function_call_output."""
        self.history.append(item)
        self._trim()

    def get_history(self) -> list[dict]:
        # I return a shallow copy so callers cannot accidentally mutate internal state.
        return list(self.history)

    def _trim(self):
        if len(self.history) > self.max_items:
            self.history = self.history[-self.max_items :]

            # I strip any orphaned function_call_output at the start of the window because
            # sending a tool result without its matching function_call triggers an API 400 error.
            while self.history and self.history[0].get("type") == "function_call_output":
                self.history.pop(0)