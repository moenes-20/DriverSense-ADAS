import carla
import time

def connect_carla(host="127.0.0.1", port=2000, timeout=10.0, tries=60):
    client = carla.Client(host, port)
    client.set_timeout(timeout)

    for i in range(tries):
        try:
            world = client.get_world()
            # petit ping
            _ = world.get_settings()
            print(f"✅ Connected to CARLA at {host}:{port} (try {i+1}/{tries})")
            return client, world
        except Exception as e:
            print(f"⏳ Waiting for CARLA... ({i+1}/{tries})  [{e}]")
            time.sleep(0.5)

    raise RuntimeError(f"❌ CARLA not reachable on {host}:{port}")

client, world = connect_carla()
