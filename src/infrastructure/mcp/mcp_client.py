import json
import asyncio
from typing import Dict, Any, List, Optional


class MCPClient:
    def __init__(self, uri: str) -> None:
        self.uri = uri
        self.connected = False

    async def connect(self) -> None:
        if not self.uri:
            return
        self.connected = True

    async def list_tools(self) -> List[Dict[str, Any]]:
        if not self.connected:
            return []
        return []

    async def call_tool(self, name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        if not self.connected:
            return {"error": "not connected"}
        if not name:
            return {"error": "invalid tool"}
        return {"tool": name, "result": {"echo": params}}

    async def close(self) -> None:
        if not self.connected:
            return
        self.connected = False
