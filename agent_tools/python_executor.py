import os
import re
import time

import queue
import threading
import contextlib

from jupyter_client import KernelManager


# Tạo sandbox để LLM viết code

class Sandbox:
    _port_lock = threading.Lock()
    _next_port = 50000

    @classmethod
    def _get_next_ports(cls, count: int = 5) -> list[int]:
        with cls._port_lock:
            ports = list(range(cls._next_port, cls._next_port + count))
            cls._next_port += count
            return ports

    def __init__(self, timeout: float):
        self._default_timeout = timeout
        self._owns_kernel = False
        self._client = None
        self._km = None

        env = os.environ.copy()
        env['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'
        env['PYDEVD_WARN_EVALUATION_TIMEOUT'] = '0'
        env['JUPYTER_PLATFORM_DIRS'] = '1'
        env['PYTHONWARNINGS'] = 'ignore'
        env['MPLBACKEND'] = 'Agg'

        ports = self._get_next_ports(5)
        self._km = KernelManager()
        self._km.shell_port = ports[0]
        self._km.iopub_port = ports[1]
        self._km.stdin_port = ports[2]
        self._km.hb_port = ports[3]
        self._km.control_port = ports[4]
        self._km.start_kernel(env=env, extra_arguments=['--Application.log_level=CRITICAL'])

        self._client = self._km.blocking_client()
        self._client.start_channels()
        self._client.wait_for_ready(timeout=self._default_timeout)
        self._owns_kernel = True

        self.execute(
            "import math\n"
            "import math\n"
            "import sympy\n"
            "import itertools"
        )

    def _format_error(self, traceback: list[str]) -> str:
        # Làm sạch thông báo lỗi do Jupyter Kernel trả về
        clean_lines = []
        for frame in traceback:
            # Bỏ qua frame liên quan đến file bên ngoài (không phải file trong ipython-input)
            # Chỉ giữ lại nhưng frame thực sự liên quan đến code được LLM viết để nó fix nếu cần
            if 'File "' in frame and "ipython-input" not in frame:
                continue
            # Loại bỏ mã màu ANSI
            clean_frame = re.sub(r"\x1b\[[0-9;]*m", "", frame)
            clean_lines.append(clean_frame)
        return "".join(clean_lines)

    def _clean_code(self, code: str) -> str:
        new_code = code.strip()
        # Xóa Markdown code fence ở đầu
        new_code = re.sub(r"^```(?:python)?\s*\n?", "", new_code, flags=re.IGNORECASE)
        # Xóa Markdown code fence ở cuối
        new_code = re.sub(r"\n?```\s*$", "", new_code)
        return new_code.strip()

    def execute(self, code: str, timeout: float | None = None) -> str:
        client = self._client
        effective_timeout = timeout or self._default_timeout

        code = self._clean_code(code)

        msg_id = client.execute(
            code, 
            store_history=True, 
            allow_stdin=False, 
            stop_on_error=False
        )

        stdout_parts = []
        stderr_parts = []

        deadline = time.monotonic() + effective_timeout
        while True:
            if time.monotonic() > deadline:
                self._km.interrupt_kernel()
                return f"[ERROR] Execution timed out after {effective_timeout} seconds."

            try:
                msg = client.get_iopub_msg(timeout=1.0)
            except queue.Empty:
                continue
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue

            msg_type = msg.get("msg_type")
            content = msg.get("content", {})

            if msg_type == "stream":
                text = content.get("text", "")
                if content.get("name") == "stdout":
                    stdout_parts.append(text)
                else:
                    stderr_parts.append(text)

            elif msg_type == "error":
                traceback_list = content.get("traceback", [])
                stderr_parts.append(self._format_error(traceback_list))

            elif msg_type in ["execute_result", "display_data"]:
                data = content.get("data", {})
                text = data.get("text/plain")
                if text:
                    stdout_parts.append(text if text.endswith("\n") else f"{text}\n")

            elif msg_type == "status":
                if content.get("execution_state") == "idle":
                    break

        stdout = "".join(stdout_parts)
        stderr = "".join(stderr_parts)

        if stderr:
            return f"{stdout.rstrip()}\n{stderr}" if stdout else stderr

        return stdout.strip() if stdout.strip() else "[WARN] No output. Use print() to see results."

    def close(self):
        with contextlib.suppress(Exception):
            if self._client:
                self._client.stop_channels()

        if self._owns_kernel and self._km is not None:
            with contextlib.suppress(Exception):
                self._km.shutdown_kernel(now=True)
            with contextlib.suppress(Exception):
                self._km.cleanup_resources()

    def reset(self):
        self.execute(
            "%reset -f\n"
            "import math\n"
            "import sympy\n"
            "import itertools"
        )

    def __del__(self):
        self.close()


# Tạo PythonTool cho phép mô hình gọi tool chạy code

class PythonExecutionTool:
    def __init__(self, cfg):
        self._local_jupyter_timeout = cfg.jupyter_timeout
        self._tool_prompt = cfg.python_execution_tool_prompt
        self.sandbox = Sandbox(timeout=self._local_jupyter_timeout)

    @property
    def instruction(self) -> str:
        return self._tool_prompt

    @property
    def tool_config(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": "python_execution_tool",
                "description": self.instruction,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": {
                            "type": "string",
                            "description": "Code Python cần thực thi.",
                        },
                    },
                    "required": ["code"],
                },
            }
        }

    def execute(self, code: str) -> str:
        # Nếu LLM thực sự gọi PythonExecutionTool thì hàm này được chạy
        try:
            execution_output = self.sandbox.execute(code)
        except TimeoutError as exc:
            execution_output = f"[ERROR] {exc}"

        return execution_output