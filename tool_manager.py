import json

from agent_tools import PythonExecutionTool

class ToolManager:
    def __init__(self, cfg):
        self.python_execution_tool = PythonExecutionTool(cfg)
        self.tools = [
            self.python_execution_tool.tool_config
        ]

    def get_tool_by_name(self, name):
        if name == "python_execution_tool":
            return self.python_execution_tool.execute

    def process_tool_calls(self, tool_calls: list[dict]):
        for tool_call in tool_calls:
            call_id: str = tool_call["id"]
            if fn_call := tool_call.get("function"):
                fn_name: str = fn_call["name"]
                fn_args: dict = json.loads(fn_call["arguments"])
                fn_res: str = self.get_tool_by_name(fn_name)(**fn_args)
                if type(fn_res) != str:
                    fn_res = json.dumps(fn_res)
    
                yield {
                    "role": "tool",
                    "content": fn_res,
                    "tool_call_id": call_id,
                }