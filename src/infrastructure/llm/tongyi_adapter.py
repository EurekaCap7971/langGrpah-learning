from typing import List, Iterable
from langchain_core.messages import HumanMessage
from utils.tongyi_model import get_tongyi_model


class TongyiAdapter:
    def __init__(self) -> None:
        self.model = get_tongyi_model()

    def ask(self, text: str) -> str:
        if not text:
            return ""
        res = self.model.invoke([HumanMessage(content=text)])
        return getattr(res, "content", "")

    def ask_stream(self, text: str) -> Iterable[str]:
        ans = self.ask(text)
        if not ans:
            yield ""
            return
        for i in range(0, len(ans), 8):
            yield ans[i : i + 8]
