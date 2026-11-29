import asyncio
import subprocess
import time

from openai import AsyncOpenAI


class Chatbot():
    def __init__(self, cfg, port: int = 8000):
        self.cfg = cfg
        self.port = port
        self.base_url = f'http://127.0.0.1:{port}/v1'
        self.api_key = 'orange'

        self.log_file = open('vllm_server.log', 'w')

        self.server_process = self._start_server()

        self.client = AsyncOpenAI(
            base_url=self.base_url, 
            api_key=self.api_key, 
            timeout=self.cfg.client_timeout
        )
        self._wait_for_server()

    def _start_server(self) -> subprocess.Popen:
        # Khởi động vLLM server
        cmd = [
            "python", "-m", "vllm.entrypoints.openai.api_server",
            "--model", self.cfg.model, "--enable-prefix-caching",
            "--tensor-parallel-size", str(self.cfg.tensor_parallel_size),
            "--dtype", self.cfg.model_dtype,
            "--max-model-len", str(self.cfg.max_model_len),
            "--gpu-memory-utilization", str(self.cfg.gpu_memory_utilization),

            "--host", "0.0.0.0",
            "--port", str(self.port),
            "--trust-remote-code",

            # Tool Calling
            "--enable-auto-tool-choice",
            "--tool-call-parser", "hermes",
        ]

        return subprocess.Popen(
            cmd,
            stdout=self.log_file,
            stderr=subprocess.STDOUT
        )

    def _wait_for_server(self):
        print('Waiting for vLLM server...')
        start_time = time.monotonic()
    
        for _ in range(self.cfg.server_timeout):
            # Kiểm tra xem server có die chưa
            return_code = self.server_process.poll()
            if return_code is not None:
                self.log_file.flush()
                with open('vllm_server.log', 'r') as log_file:
                    logs = log_file.read()
                raise RuntimeError(f'Server died with code {return_code}. Full logs:\n{logs}\n')

            # Nếu chưa die, kiểm tra xem list được model (khởi tạo xong) chưa
            try:
                self.client.models.list()
                elapsed = time.monotonic() - start_time
                print(f'Server is ready (took {elapsed:.2f} seconds).\n')
                return
            except Exception:
                time.sleep(1)
    
        raise RuntimeError('Server failed to start (timeout).\n')

    def stream(self, messages: list, tools: list | None, sampling_params: dict, enable_thinking: bool = True):
        stream = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=messages,
            tools=tools,
            stream=True,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": enable_thinking}
            },
            **sampling_params
        )

        # for chunk in stream:
        #     delta = chunk.choices[0].delta
        #     if delta.content:
        #         yield delta.content
        yield from stream

    async def response(self, messages: list, tools: list | None, sampling_params: dict, enable_thinking: bool = True, repetition_penalty: float = 1.0):
        response = await self.client.chat.completions.create(
            model=self.cfg.model,
            messages=messages,
            tools=tools,
            stream=False,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": enable_thinking},
                "repetition_penalty": repetition_penalty,
            },
            **sampling_params
        )

        # return response.choices[0].message.content
        return response