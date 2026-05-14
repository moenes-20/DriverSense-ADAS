import random
import time
import carla

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(10.0)
world = client.get_world()

traffic_manager = client.get_trafficmanager(8000)
traffic_manager.set_synchronous_mode(False)

blueprints = world.get_blueprint_library().filter("vehicle.*")
spawn_points = world.get_map().get_spawn_points()

random.shuffle(spawn_points)

N = 100  # عدد السيارات
vehicles = []

for sp in spawn_points[:N]:
    bp = random.choice(blueprints)
    v = world.try_spawn_actor(bp, sp)
    if v:
        v.set_autopilot(True, traffic_manager.get_port())
        vehicles.append(v)

print(f"✅ Spawned {len(vehicles)} vehicles (autopilot)")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pass
