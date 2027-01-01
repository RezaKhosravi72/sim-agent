"""A stand-in for the language model: it plays back prepared replies. So the tests need no model, no key and no money."""
from types import SimpleNamespace as NS


def call(name, **arguments):
    return NS(type="tool_use", id=f"call_{name}", name=name, input=arguments)


def text(words):
    return NS(type="text", text=words)


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        blocks = self.replies.pop(0)
        blocks = blocks if isinstance(blocks, list) else [blocks]
        stop = "tool_use" if any(b.type == "tool_use" for b in blocks) else "end_turn"
        return NS(content=blocks, stop_reason=stop, usage=NS(input_tokens=100, output_tokens=10, cache_read_input_tokens=0))
