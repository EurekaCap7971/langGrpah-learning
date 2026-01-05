from fastmcp import Client

class McpAgentClient(Client):
    
    def __init__(self, transport, **kwargs):
        super().__init__(transport, **kwargs)

    