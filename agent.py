from transformers import AutoTokenizer

from chatbot import Chatbot
from tool_manager import ToolManager


class Agent:
    def __init__(self, cfg, chatbot: Chatbot, tool_manager: ToolManager):
        self.cfg = cfg

        self.chatbot = chatbot
        self.tool_manager = tool_manager

        self.tokenizer = AutoTokenizer.from_pretrained(
            cfg.model,
            trust_remote_code=True
        )
        self.max_model_len = cfg.max_model_len

    def count_tokens(self, messages):
        token_ids = self.tokenizer.apply_chat_template(
            messages,
            tools=self.tool_manager.tools,
            tokenize=True,
            add_generation_prompt=True
        )
        return len(token_ids)

    def run(self, messages, temperature=0.2, top_p=0.8, max_token=2048, enable_thinking=False, repetition_penalty=1.05, max_iterations=15, max_tool_calls=40):
        sampling_params = {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_token,
        }

        total_tool_calls = 0

        for iteration in range(max_iterations):
            if self.count_tokens(messages) >= self.max_model_len:
                return messages
            
            response = self.chatbot.response(messages=messages,
                                             tools=self.tool_manager.tools,
                                             sampling_params=sampling_params,
                                             enable_thinking=enable_thinking,
                                             repetition_penalty=repetition_penalty)
            messages.append(response.choices[0].message.model_dump(exclude_none=True))

            if tool_calls := messages[-1].get("tool_calls", None):
                if total_tool_calls + len(tool_calls) > max_tool_calls:
                    # raise RuntimeError("Tool call budget exceeded.")
                    return messages
                total_tool_calls += len(tool_calls)
                for tool_message in self.tool_manager.process_tool_calls(tool_calls):
                    messages.append(tool_message)

            else:
                # if response.choices[0].finish_reason == "length":
                #     raise RuntimeError("LLM generation reached max_tokens.")
                return messages

        # raise RuntimeError("Maximum agent iterations exceeded.")
        return messages