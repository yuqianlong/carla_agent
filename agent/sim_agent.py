import asyncio
import json
import os
import re
import sys
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from openai import OpenAI

from agent.mcp import my_server
from carla_sim.env import CarlaEnv


class LocalMCPClient:
    def __init__(self):
        self._server = my_server.mcp

    async def __aenter__(self) -> "LocalMCPClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def list_tools(self) -> List[Any]:
        return self._server.list_tools()

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        return self._server.call_tool(name, arguments)


class SimAgent:
    """使用 Qwen 选择工具，并通过 MCP 调用 my_server.py 中的工具。"""

    def __init__(
        self,
        model: str = "qwen3.7-plus",
        api_key: Optional[str] = None,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        env: Optional[CarlaEnv] = None,
        mcp_client: Optional[Any] = None,
    ) -> None:
        if env is not None:
            my_server.set_env(env)
        if mcp_client is not None:
            self.mcp_client = mcp_client
        else:
            self.mcp_client = LocalMCPClient()
        self.model = model
        resolved_api_key = api_key or os.getenv("DASHSCOPE_API_KEY")
        if not resolved_api_key:
            raise ValueError("DASHSCOPE_API_KEY is required to initialize SimAgent.")
        self.qwen_client = OpenAI(api_key=resolved_api_key, base_url=base_url)
        self._status_len = 0
        # 历史对话：chat_history 用于滑动窗口，chat_history_all 保留全部记录
        self.chat_history: List[Dict[str, str]] = []
        self.chat_history_all: List[Dict[str, str]] = []

    def _set_status(self, text: str) -> None:
        ansi_prefix = "\x1b[100m\x1b[97m"
        ansi_reset = "\x1b[0m"
        try:
            width = shutil.get_terminal_size().columns
        except Exception:
            width = 0
        lines = text.splitlines() or [""]
        for line in lines:
            content = f" {line} "
            padded = content.ljust(width) if width > 0 else content
            display_text = f"{ansi_prefix}{padded}{ansi_reset}"
            print(display_text, flush=True)

    def _qwen_chat(
        self,
        input: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        response = self.qwen_client.chat.completions.create(
            model=self.model,
            messages=input,
        )
        content = response.choices[0].message.content or ""
        return {"text": content}

    def _append_history(self, user_text: str, assistant_text: str) -> None:
        self.chat_history.extend(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
        )
        self.chat_history = self.chat_history[-10:]
        self.chat_history_all.extend(
            [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
        )

    @staticmethod
    def _format_tool_history(history_tool_results: List[List[Dict[str, Any]]]) -> str:
        if not history_tool_results:
            return "None"
        flattened = []
        for batch in history_tool_results:
            flattened.extend(batch)
        history_lines = []
        for item in flattened:
            line = json.dumps(item, ensure_ascii=True)
            history_lines.append(f"- {line}")
        return "\n".join(history_lines) if history_lines else "None"

    @staticmethod
    def _tool_result_to_content(result: Any) -> str:
        if getattr(result, "structured_content", None) is not None:
            return json.dumps(result.structured_content)
        if getattr(result, "data", None) is not None:
            return json.dumps(result.data)
        return str(result)
    
    def _tool_text_to_json_list(self, output_text: str) -> List[Dict[str, Any]]:
        match = re.search(r"<tools>(.*?)</tools>", output_text, flags=re.DOTALL | re.IGNORECASE)
        if not match:
            return []

        content = match.group(1).strip()
        if content.upper() == "DONE":
            return []

        try:
            parsed = json.loads(content)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass

        start = content.find("[")
        end = content.rfind("]")
        if start != -1 and end != -1 and end > start:
            try:
                parsed = json.loads(content[start : end + 1])
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                return []

        return []

    async def _call_tools(self, client: Any, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        tool_messages = []
        for call in tool_calls:
            name = call.get("name")
            arguments = call.get("args", {})
            if not name:
                continue
            args_text = json.dumps(arguments, ensure_ascii=True)
            self._set_status(f"Tool: {name} args={args_text}")
            result = await client.call_tool(name, arguments)
            content = self._tool_result_to_content(result)
            tool_messages.append(
                {
                    "role": "tool",
                    "name": name,
                    "args": arguments,
                    "result": content,
                }
            )
        return tool_messages

    async def run(self, prompt: str) -> str:
        async with self.mcp_client as client:
            mcp_tools = await client.list_tools()
            tool_desc_lines = []
            for tool in mcp_tools:
                params = ", ".join(tool.params)
                tool_desc_lines.append(f"- {tool.name}: {tool.description or ''} params=[{params}]")
            tool_desc = "\n".join(tool_desc_lines) if tool_desc_lines else "None"

            act_cnt = 0
            history_tool_results = []
            while True:
                act_cnt += 1
                if act_cnt == 11:
                    self._set_status("Done")
                    tool_history_text = self._format_tool_history(history_tool_results)
                    assistant_text = (
                        f"Tool call history:\n{tool_history_text}\n\n"
                        "Final answer:\n执行失败！"
                    )
                    self._append_history(prompt, assistant_text)
                    return "执行失败！"

                history_text = self._format_tool_history(history_tool_results)
                system_prompt = (
                    "You are a tool-using traffic simulation assistant.\n"
                    "You can use the following tools to address the user's questions.\n"
                    f"Tool list:\n{tool_desc}\n\n"
                    f"Tool call history:\n{history_text}\n\n"
                    "Reply using EXACTLY these three tags and nothing else.\n"
                    "<thinking>\n"
                    "Review the tool call history and determine whether the task is completed.\n"
                    "If the task is not completed, figure out how to invoke tools to finish the task.\n"
                    "If the task is completed, summarize HOW TOOLS WERE USED to finish this task."
                    "</thinking>\n"
                    "<tools>\n"
                    "- If you need tools, output ONLY a raw JSON list, no markdown, no extra text.\n"
                    "- Each item must be: {\"name\": tool_name, \"args\": {params}}\n"
                    "- If no tools are needed, output ONLY: []\n"
                    "</tools>\n"
                    "<answer>\n"
                    "- Decide if the user question is fully completed.\n"
                    "- If completed, reply in concise language about completion status and HOW TOOLS WERE USED to finish this task.\n"
                    "- If not completed, leave this tag empty.\n"
                    "</answer>\n\n"
                )
                input = [
                    {"role": "system", "content": system_prompt},
                    *self.chat_history,
                    {"role": "user", "content": prompt},
                ]
                
                self._set_status(f"Round {act_cnt}")
                output = self._qwen_chat(input)
                output_text = output.get("text", "")
                self._set_status(output_text)

                tool_calls = self._tool_text_to_json_list(output_text)

                # 检测是否有回答
                answer_match = re.search(r"<answer>(.*?)</answer>", output_text, flags=re.DOTALL | re.IGNORECASE)
                if answer_match:
                    final_answer = answer_match.group(1).strip()
                    if final_answer:
                        self._set_status("Done")
                        tool_history_text = self._format_tool_history(history_tool_results)
                        assistant_text = (
                            f"Tool call history:\n{tool_history_text}\n\n"
                            f"Final answer:\n{final_answer}"
                        )
                        self._append_history(prompt, assistant_text)
                        return final_answer

                tool_messages = await self._call_tools(client, tool_calls)
                history_tool_results.append(tool_messages)

    def run_sync(self, prompt: str) -> str:
        return asyncio.run(self.run(prompt))


if __name__ == "__main__":
    agent = SimAgent()
    print(agent.run_sync("Use the add tool to compute 12 + 30."))
