from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import random

import carla



@dataclass
class CarlaEnvConfig:
	"""最小化 CARLA 环境的配置。"""
	host: str = "localhost"
	port: int = 2000
	timeout_s: float = 10.0
	map_name: Optional[str] = "Town03"
	fixed_delta_seconds: float = 0.05
	synchronous_mode: bool = True
	vehicle_filter: str = "vehicle.tesla.model3"
	num_vehicles: int = 200
	show_vehicle_ids: bool = True


class CarlaEnv:
	""" CARLA 环境封装，包含 reset/step/close 生命周期。"""
	def __init__(self, config: Optional[CarlaEnvConfig] = None):
		# 将配置集中管理，便于调用方覆盖默认值。
		self.config = config or CarlaEnvConfig()
		# 连接到 CARLA 服务器。
		self.client = carla.Client(self.config.host, self.config.port)
		self.client.set_timeout(self.config.timeout_s)

		# 如果指定了地图则加载，否则复用当前已加载的世界。
		if self.config.map_name:
			self.world = self.client.load_world(self.config.map_name)
		else:
			self.world = self.client.get_world()

		# 缓存原始设置，便于 close() 时恢复。
		self._original_settings = self.world.get_settings()
		# 设置同步模式以保证步进可控。
		self._set_sync_mode(self.config.synchronous_mode)

		# 保存常用句柄。
		self.blueprint_library = self.world.get_blueprint_library()
		self.actors: list[carla.Vehicle] = []
		self.step_count = 0
		self._commands: list[Dict[str, object]] = []

		self.view_vehicle_id: Optional[int] = None

		self.reset()

	def reset(self, num_vehicles: Optional[int] = None) -> Dict[str, Tuple[float, float, float]]:
		"""重置世界并生成多辆车。"""
		self._cleanup()
		self.step_count = 0
		self._commands = []

		# 随机打散出生点并尝试生成车辆。
		spawn_points = self.world.get_map().get_spawn_points()
		if not spawn_points:
			raise RuntimeError("No spawn points available in the map.")

		bp = self.blueprint_library.find(self.config.vehicle_filter)
		spawn_candidates = list(spawn_points)
		random.shuffle(spawn_candidates)
		target_vehicle_count = self.config.num_vehicles if num_vehicles is None else num_vehicles
		for spawn_point in spawn_candidates:
			if len(self.actors) >= target_vehicle_count:
				break
			vehicle = self.world.try_spawn_actor(bp, spawn_point)
			if vehicle is not None:
				vehicle.set_autopilot(True)
				self.actors.append(vehicle)

		if not self.actors:
			raise RuntimeError("Failed to spawn any vehicles.")

		# 先推进一帧，确保物理/传感器状态刷新。
		self._tick()
		self._draw_vehicle_ids()
		self._set_bev_free_view()
		return self._get_obs()

	def step(self):
		"""施加控制并推进一次仿真。

		action: (throttle, steer, brake) 取值范围分别为 [0..1], [-1..1], [0..1]。
		"""
		
		
		if not self.actors:
			raise RuntimeError("Call reset() before step().")

		# 控制执行
		self._apply_commands()

		# 推进仿真并更新计数。
		self._tick()
		self._bind_bev_view(self.view_vehicle_id)
		self.step_count += 1
		
		# 维护有效车辆列表
		self.actors = [actor for actor in self.actors if actor.is_alive]
		self._draw_vehicle_ids()
		
		return

	def close(self) -> None:
		"""销毁所有 actor，并恢复 CARLA 原始设置。"""
		self._cleanup()
		self._restore_settings()

	def _get_obs(self) -> Dict[str, Tuple[float, float, float]]:
		"""返回观测字典。"""
		if not self.actors:
			raise RuntimeError("Vehicle not initialized.")

		main_vehicle = self.actors[0]
		transform = main_vehicle.get_transform()
		velocity = main_vehicle.get_velocity()
		acceleration = main_vehicle.get_acceleration()

		# 观测用元组表示，便于序列化。
		return {
			"location": (transform.location.x, transform.location.y, transform.location.z),
			"rotation": (transform.rotation.pitch, transform.rotation.yaw, transform.rotation.roll),
			"velocity": (velocity.x, velocity.y, velocity.z),
			"acceleration": (acceleration.x, acceleration.y, acceleration.z),
		}

	def _set_sync_mode(self, enable: bool) -> None:
		# 同步模式下仅在 tick() 调用时推进。
		settings = self.world.get_settings()
		settings.synchronous_mode = enable
		settings.fixed_delta_seconds = self.config.fixed_delta_seconds if enable else None
		self.world.apply_settings(settings)

	def _restore_settings(self) -> None:
		# 恢复创建环境前的设置。
		self.world.apply_settings(self._original_settings)

	def _tick(self) -> None:
		# 同步用 tick()；异步用 wait_for_tick() 阻塞到新帧。
		if self.config.synchronous_mode:
			self.world.tick()
		else:
			self.world.wait_for_tick()

	def _draw_vehicle_ids(self) -> None:
		if not self.config.show_vehicle_ids:
			return
		life_time = max(0.1, self.config.fixed_delta_seconds * 3)
		for actor in self.actors:
			if not actor.is_alive:
				continue
			location = actor.get_location()
			label_location = carla.Location(location.x, location.y, location.z + 2.5)
			self.world.debug.draw_string(
				label_location,
				str(actor.id),
				draw_shadow=True,
				color=carla.Color(255, 255, 0),
				life_time=life_time,
				persistent_lines=False,
			)

	def _cleanup(self) -> None:
		# 销毁全部生成的 actor，避免资源泄漏。
		for actor in self.actors:
			if actor.is_alive:
				actor.destroy()
		self.actors = []
		self._commands = []

	def _apply_vehicle_command(
		self,
		command: Dict[str, object],
	) -> bool:
		actors_by_id = {actor.id: actor for actor in self.actors if actor.is_alive}
		actor = actors_by_id.get(int(command["vehicle_id"]))
		if actor is None:
			return False
		control = actor.get_control()
		if command.get("throttle") is not None:
			control.throttle = float(command["throttle"])
		if command.get("steer") is not None:
			control.steer = float(command["steer"])
		if command.get("brake") is not None:
			control.brake = float(command["brake"])
		actor.set_autopilot(False)
		actor.apply_control(control)
		if self.step_count == command["end_step"] and command.get("restore_autopilot", True):
			actor.set_autopilot(True)
		return True

	def _apply_commands(self) -> None:
		if not self._commands:
			return
		current_step = self.step_count
		active: list[Dict[str, object]] = []
		for command in self._commands:
			if int(command["start_step"]) <= current_step <= int(command["end_step"]):
				if command["command_name"] == "vehicle_control":
					self._apply_vehicle_command(command)
				active.append(command)

		self._commands = active
	
	"""
	--------------------------------------------------------
	 ENV_TOOLS
	--------------------------------------------------------
	"""
	def _bind_bev_view(
		self,
		vehicle_id: Optional[int],
	) -> Dict[str, object]:
		"""Bind spectator view to a vehicle from a BEV (top-down) camera."""
		if vehicle_id is None:
			return {"status": "free"}

		height = 40.0
		actors_by_id = {actor.id: actor for actor in self.actors}
		actor = actors_by_id.get(vehicle_id)
		if actor is None:
			return {"status": "not_found", "vehicle_id": vehicle_id}
		

		vehicle_transform = actor.get_transform()
		location = vehicle_transform.location
		spectator = self.world.get_spectator()
		spectator_transform = carla.Transform(
			carla.Location(location.x, location.y, height),
			carla.Rotation(pitch=-90, yaw=90.0, roll=0.0),
		)
		spectator.set_transform(spectator_transform)
		return 

	def _set_bev_free_view(self) -> None:
		# 不绑定车辆，仅将观测视角切到俯视 BEV 位置。
		spectator = self.world.get_spectator()
		current = spectator.get_transform()
		location = current.location
		spectator_transform = carla.Transform(
			carla.Location(location.x, location.y, location.z + 30.0),
			carla.Rotation(pitch=-90.0, yaw=current.rotation.yaw, roll=0.0),
		)
		spectator.set_transform(spectator_transform)
