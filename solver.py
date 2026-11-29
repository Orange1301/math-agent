import re
import asyncio
from collections import Counter

from chatbot import Chatbot
from tool_manager import ToolManager
from agent import Agent


class Solver:
	def __init__(self, cfg):
		self.chatbot = Chatbot(cfg)
		self.tool_manager = ToolManager(cfg)
		self.agent = Agent(cfg, self.chatbot, self.tool_manager)

	async def solve(problem, n_agents=5, threshold=3):
		messages = [
			{"role": "system", "content": system_prompt},
			{"role": "user", "content": problem}
		]

		tasks = [
			asyncio.create_task(
				self.agent.run(
					messages=messages,
					temperature=0.2 * (i + 1)
				)
			)
			for i in range(n_agents)
		]

		votes = Counter()
		results = []
		selected_answer = None

		try:
			async for completed in asyncio.as_completed(tasks):
				answer = self._select_answer(completed.result())
				votes[answer] += 1

				if answer is not None and votes[answer] >= threshold:
					selected_answer = answer
					break
		finally:
			# Nếu xong sớm thì hủy các agent còn lại
			for task in tasks:
				if not task.done():
					task.cancel()
			# Chờ cancel xong
			await asyncio.gather(*tasks, return_exceptions=True)

		if selected_answer:
			return selected_answer

		selected_answer, count = votes.most_common(1)[0]

		return selected_answer


	def _select_answer(self, messages):
		answer = None

		match = re.search(r'\\boxed\{(\d+)\}', messages[-1]["content"])
		if match:
			answer = match.group(1)

		return answer