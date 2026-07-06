from dataclasses import dataclass
from inspect import signature
from typing import Any, Callable, Dict, List, Optional, Tuple

import carla

from carla_sim.env import CarlaEnv, CarlaEnvConfig


@dataclass
class ToolSpec:
    # 工具的元信息，用于列出工具和调用工具。
    name: str
    description: str
    params: List[str]
    handler: Callable[..., Any]


class SimpleMCP:
    # 简化版的工具注册与调用中心（本地进程内使用）。
    def __init__(self, name: str) -> None:
        self.name = name
        self._tools: Dict[str, ToolSpec] = {}

    def tool(self, func: Callable[..., Any]) -> Callable[..., Any]:
        # 将普通函数注册为工具。
        sig = signature(func)
        params = list(sig.parameters.keys())
        spec = ToolSpec(
            name=func.__name__,
            description=(func.__doc__ or "").strip(),
            params=params,
            handler=func,
        )
        self._tools[spec.name] = spec
        return func

    def list_tools(self) -> List[ToolSpec]:
        # 返回所有工具的元信息，供模型选择。
        return list(self._tools.values())

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        # 根据名字调用工具函数。
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name].handler(**arguments)



mcp = SimpleMCP("My MCP Server")

_ENV: Optional[CarlaEnv] = None
_CONFIG: Optional[CarlaEnvConfig] = None


def set_env(env: CarlaEnv, config: Optional[CarlaEnvConfig] = None) -> None:
    """Inject a CarlaEnv created by the main loop (same process only)."""
    # 主循环注入 env，确保工具操作的是同一个 CARLA 环境。
    global _ENV, _CONFIG
    _ENV = env
    _CONFIG = config or env.config


def get_env() -> Optional[CarlaEnv]:
    # 需要时取出当前 env（可能为空）。
    return _ENV


def _ensure_env(config: Optional[CarlaEnvConfig] = None) -> CarlaEnv:
    # 若未注入，则兜底创建一个 env。
    global _ENV, _CONFIG
    if _ENV is None:
        _CONFIG = config or CarlaEnvConfig()
        _ENV = CarlaEnv(_CONFIG)
    return _ENV

@mcp.tool
def reset_sim(num_vehicles: int = 200) -> Dict[str, object]:
    """Reset the sim with a target vehicle count."""
    # 重置仿真并生成车辆，返回首次观测。
    if num_vehicles < 1:
        raise ValueError("num_vehicles must be >= 1")

    env = _ensure_env()
    env.config.num_vehicles = num_vehicles
    env.reset(num_vehicles=num_vehicles)
    return f"Reset with {num_vehicles} vehicle succesfully."


@mcp.tool
def step_sim(steps: int = 1) -> Dict[str, object]:
    """Advance the sim a number of steps and return the last observation."""
    # 推进仿真若干步，返回最后一次观测。
    env = _ensure_env()
    for _ in range(max(1, steps)):
        env.step()
    return {"status": "stepped"}


@mcp.tool
def control_vehicle(
    vehicle_id: int,
    throttle: Optional[float] = None,
    steer: Optional[float] = None,
    brake: Optional[float] = None,
    duration_s: float = 0.1,
) -> Dict[str, object]:
    """Queue a short timed control command for a vehicle.

    For stop, park, or stay-stopped requests, use stop_vehicle instead.
    """
    env = _ensure_env()
    if duration_s <= 0:
        raise ValueError("duration_s must be > 0")
    steps = max(1, int(round(duration_s / env.config.fixed_delta_seconds)))
    command = {
        "command_name": "vehicle_control",
        "vehicle_id": vehicle_id,
        "throttle": throttle,
        "steer": steer,
        "brake": brake,
        "start_step": env.step_count,
        "end_step": env.step_count + steps,
        "restore_autopilot": True,
    }
    env._commands.append(command)
    return {
        "status": "queued",
        "vehicle_id": vehicle_id,
        "duration_s": duration_s,
        "steps": steps,
    }


@mcp.tool
def stop_vehicle(
    vehicle_id: int,
    duration_s: float = 3600.0,
    restore_autopilot: bool = False,
) -> Dict[str, object]:
    """Stop, park, or hold one vehicle by disabling autopilot and applying full brake.

    Use this when the user asks a vehicle to stop, park, or stay stopped.
    """
    env = _ensure_env()
    if duration_s <= 0:
        raise ValueError("duration_s must be > 0")

    actors_by_id = {actor.id: actor for actor in env.actors if actor.is_alive}
    actor = actors_by_id.get(vehicle_id)
    if actor is None:
        return {
            "status": "not_found",
            "vehicle_id": vehicle_id,
        }

    actor.set_autopilot(False)
    control = actor.get_control()
    control.throttle = 0.0
    control.brake = 1.0
    actor.apply_control(control)

    steps = max(1, int(round(duration_s / env.config.fixed_delta_seconds)))
    command = {
        "command_name": "vehicle_control",
        "vehicle_id": vehicle_id,
        "throttle": 0.0,
        "steer": None,
        "brake": 1.0,
        "start_step": env.step_count,
        "end_step": env.step_count + steps,
        "restore_autopilot": restore_autopilot,
    }
    env._commands.append(command)
    return {
        "status": "stopping",
        "vehicle_id": vehicle_id,
        "duration_s": duration_s,
        "restore_autopilot": restore_autopilot,
    }


def _vehicle_state(actor: Any) -> Dict[str, object]:
    transform = actor.get_transform()
    velocity = actor.get_velocity()
    acceleration = actor.get_acceleration()
    return {
        "id": actor.id,
        "alive": actor.is_alive,
        "location": (transform.location.x, transform.location.y, transform.location.z),
        "rotation": (transform.rotation.pitch, transform.rotation.yaw, transform.rotation.roll),
        "velocity": (velocity.x, velocity.y, velocity.z),
        "acceleration": (acceleration.x, acceleration.y, acceleration.z),
    }


@mcp.tool
def get_state(vehicle_ids: Optional[List[int]] = None) -> Dict[str, object]:
    """Return vehicle list and status info for the requested vehicles."""
    # 仅返回简要状态，不推进仿真。
    env = _ensure_env()
    actors_by_id = {actor.id: actor for actor in env.actors}

    if vehicle_ids:
        target_ids = vehicle_ids
    else:
        target_ids = [actor.id for actor in env.actors if actor.is_alive]

    vehicles: List[Dict[str, object]] = []
    missing_ids: List[int] = []
    for actor_id in target_ids:
        actor = actors_by_id.get(actor_id)
        if actor is None:
            missing_ids.append(actor_id)
            continue
        vehicles.append(_vehicle_state(actor))

    return {
        "vehicle_count": len(vehicles),
        "vehicle_ids": [item["id"] for item in vehicles],
        "vehicles": vehicles,
        "missing_vehicle_ids": missing_ids,
    }

@mcp.tool
def get_traffic_light_state(traffic_light_ids: Optional[List[int]] = None) -> Dict[str, object]:
    """Return status info for the requested traffic lights. If traffic_light_ids is empty, return all available traffic light IDs and their states."""
    env = _ensure_env()
    traffic_lights = env.world.get_actors().filter("traffic.traffic_light*")
    lights_by_id = {actor.id: actor for actor in traffic_lights}

    if traffic_light_ids:
        target_ids = traffic_light_ids
    else:
        target_ids = list(lights_by_id.keys())

    lights: List[Dict[str, object]] = []
    missing_ids: List[int] = []
    for light_id in target_ids:
        actor = lights_by_id.get(light_id)
        if actor is None:
            missing_ids.append(light_id)
            continue
        lights.append(
            {
                "id": actor.id,
                "state": str(actor.get_state()),
                "frozen": actor.is_frozen(),
            }
        )

    return {
        "traffic_light_count": len(lights),
        "traffic_light_ids": [item["id"] for item in lights],
        "traffic_lights": lights,
        "missing_traffic_light_ids": missing_ids,
    }


@mcp.tool
def set_traffic_light_state(
    traffic_light_id: int,
    state: str,
    freeze: Optional[bool] = None,
) -> Dict[str, object]:
    """Set state for one traffic light by ID.

    Supported state values: Red, Yellow, Green, Off.
    """
    env = _ensure_env()
    actor = env.world.get_actor(traffic_light_id)
    if actor is None:
        return {
            "status": "not_found",
            "traffic_light_id": traffic_light_id,
            "message": f"Traffic light {traffic_light_id} not found.",
        }

    # Ensure target actor supports traffic-light controls.
    if not hasattr(actor, "set_state"):
        return {
            "status": "invalid_actor",
            "traffic_light_id": traffic_light_id,
            "message": f"Actor {traffic_light_id} is not a traffic light.",
        }

    state_map = {
        "red": carla.TrafficLightState.Red,
        "yellow": carla.TrafficLightState.Yellow,
        "green": carla.TrafficLightState.Green,
        "off": carla.TrafficLightState.Off,
    }
    target_state = state_map.get(state.strip().lower())
    if target_state is None:
        return {
            "status": "invalid_state",
            "traffic_light_id": traffic_light_id,
            "message": "state must be one of: Red, Yellow, Green, Off.",
        }

    actor.set_state(target_state)
    if freeze is not None:
        actor.freeze(freeze)

    return {
        "status": "ok",
        "traffic_light_id": traffic_light_id,
        "state": str(actor.get_state()),
        "frozen": actor.is_frozen(),
    }

@mcp.tool
def bind_bev_view(
    vehicle_id: Optional[int] = None,
) -> Dict[str, object]:
    """Bind spectator view to a vehicle from a BEV (top-down) camera."""
    env = _ensure_env()
    if vehicle_id is None:
        env.view_vehicle_id = None
        return "Free view successfully."

    actors_by_id = {actor.id: actor for actor in env.actors}
    if vehicle_id not in actors_by_id:
        return f"Not found vehicle {vehicle_id}."

    env.view_vehicle_id = vehicle_id
    env._bind_bev_view(vehicle_id)
    return f"Bind spectator view to {vehicle_id} successfully."


@mcp.tool
def bind_bev_view_to_traffic_light(traffic_light_id: int) -> Dict[str, object]:
    """Bind spectator view to a traffic light from a BEV (top-down) camera."""
    env = _ensure_env()
    traffic_light = env.world.get_actor(traffic_light_id)
    if traffic_light is None:
        return {
            "status": "not_found",
            "traffic_light_id": traffic_light_id,
            "message": f"Traffic light {traffic_light_id} not found.",
        }

    if not hasattr(traffic_light, "get_transform"):
        return {
            "status": "invalid_actor",
            "traffic_light_id": traffic_light_id,
            "message": f"Actor {traffic_light_id} is not a traffic light.",
        }

    height = 40.0
    traffic_light_transform = traffic_light.get_transform()
    location = traffic_light_transform.location
    spectator = env.world.get_spectator()
    spectator_transform = carla.Transform(
        carla.Location(location.x, location.y, height),
        carla.Rotation(pitch=-90, yaw=90.0, roll=0.0),
    )
    spectator.set_transform(spectator_transform)
    
    env.world.tick()
    return {
        "status": "ok",
        "traffic_light_id": traffic_light_id,
        "message": f"Bind spectator view to traffic light {traffic_light_id} successfully.",
    }

@mcp.tool
def set_weather(preset: str = "ClearNoon") -> str:
    """Set weather using a CARLA preset name.

    Optional preset values:
    ClearNoon, ClearSunset, CloudyNoon, CloudySunset, WetNoon, WetSunset,
    SoftRainNoon, SoftRainSunset, HardRainNoon, HardRainSunset,
    WetCloudyNoon, WetCloudySunset.
    """
    env = _ensure_env()
    presets = {
        "ClearNoon": carla.WeatherParameters.ClearNoon,
        "ClearSunset": carla.WeatherParameters.ClearSunset,
        "CloudyNoon": carla.WeatherParameters.CloudyNoon,
        "CloudySunset": carla.WeatherParameters.CloudySunset,
        "WetNoon": carla.WeatherParameters.WetNoon,
        "WetSunset": carla.WeatherParameters.WetSunset,
        "SoftRainNoon": carla.WeatherParameters.SoftRainNoon,
        "SoftRainSunset": carla.WeatherParameters.SoftRainSunset,
        "HardRainNoon": carla.WeatherParameters.HardRainNoon,
        "HardRainSunset": carla.WeatherParameters.HardRainSunset,
        "WetCloudyNoon": carla.WeatherParameters.WetCloudyNoon,
        "WetCloudySunset": carla.WeatherParameters.WetCloudySunset,
    }
    weather = presets.get(preset)
    if weather is None:
        return f"Unknown weather preset: {preset}."
    env.world.set_weather(weather)
    return f"Weather set to {preset} successfully."


@mcp.tool
def close_sim() -> str:
    """Shutdown the sim and cleanup actors."""
    # 关闭并清理环境。
    global _ENV
    if _ENV is None:
        return "already_closed"
    _ENV.close()
    _ENV = None
    return "closed"





if __name__ == "__main__":
    print("SimpleMCP is in-process only. Import and call tools directly.")
