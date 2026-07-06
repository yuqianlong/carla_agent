from __future__ import annotations

import threading
import time

from agent.sim_agent import SimAgent
from carla_sim.env import CarlaEnv, CarlaEnvConfig


def main() -> None:
	config = CarlaEnvConfig()
	env = CarlaEnv(config)

	agent = SimAgent(env=env)
	pause_symbol = "."
	print(f"Sim demo ready. Type a prompt, '{pause_symbol}' to pause/resume, or 'exit' to quit.")

	pause_event = threading.Event()
	stop_event = threading.Event()
	user_paused = False

	def stepper() -> None:
		while not stop_event.is_set():
			if not pause_event.is_set():
				env.step()
				time.sleep(0.1)
			else:
				time.sleep(0.05)

	thread = threading.Thread(target=stepper, daemon=True)
	thread.start()

	while True:
		prompt = input(">>> ").strip()
		if not prompt:
			continue
		if prompt.lower() in {"exit", "quit"}:
			break 
		if prompt == pause_symbol:
			user_paused = not user_paused
			if user_paused:
				pause_event.set()
				print("Simulation paused.")
			else:
				pause_event.clear()
				print("Simulation resumed.")
			continue
		was_paused = pause_event.is_set()
		pause_event.set()
		response = agent.run_sync(prompt)
		print(f"\nSimClaw:{response}\n")
		print()
		if not was_paused:
			pause_event.clear()

	stop_event.set()
	thread.join(timeout=1)


if __name__ == "__main__":
	main()

"""
初始化一个200辆车的场景，并且由于某个信号灯故障导致常红，引起交通阻塞，视角切换到故障信号灯方便观察

"""
