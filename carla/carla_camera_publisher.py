import time
import math
import json
import zmq
import cv2
import numpy as np
import carla

ctx = zmq.Context()
pub = ctx.socket(zmq.PUB)
pub.bind("tcp://*:5558")
print("✅ ZMQ PUB video+metrics tcp://*:5558")

FIXED_VEHICLE_CANDIDATES = [
    "vehicle.tesla.model3",
    "vehicle.lincoln.mkz_2020",
    "vehicle.audi.tt",
    "vehicle.mercedes.coupe",
]
SPAWN_INDEX = 0

# ---------------------------------------------------------------------------
# Perception safety thresholds
# ---------------------------------------------------------------------------

# Distance (m) ahead within which a vehicle is flagged as a front obstacle
FRONT_OBSTACLE_DIST_M = 25.0

# Lateral band (m) checked on the right side for occupancy
RIGHT_SIDE_LATERAL_M = 4.5

# Longitudinal range (m) checked for right-side vehicles (rear to front)
RIGHT_SIDE_REAR_M  = 8.0
RIGHT_SIDE_FRONT_M = 20.0

# Distance below which right lane is considered "too close" (i.e. occupied)
RIGHT_LANE_CLEAR_M = 15.0


# ===================== CARLA helpers =====================

def connect_to_carla(max_retries=30, delay=1.0):
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(5.0)
    for i in range(max_retries):
        try:
            world = client.get_world()
            print("✅ CARLA world ready")
            return client, world
        except RuntimeError:
            print(f"⏳ Waiting for CARLA... ({i + 1}/{max_retries})")
            time.sleep(delay)
    raise RuntimeError("❌ CARLA not ready")


def choose_fixed_vehicle_blueprint(world):
    bp_lib = world.get_blueprint_library()
    for bp_id in FIXED_VEHICLE_CANDIDATES:
        try:
            bp = bp_lib.find(bp_id)
            if bp is not None:
                return bp
        except Exception:
            pass
    vehicles = bp_lib.filter("vehicle.*")
    if not vehicles:
        raise RuntimeError("❌ No vehicle blueprint found")
    return vehicles[0]


def get_spawn_point(world, index=SPAWN_INDEX):
    sps = world.get_map().get_spawn_points()
    if not sps:
        raise RuntimeError("❌ No spawn points available")
    return sps[index % len(sps)]


def get_hero(world):
    for actor in world.get_actors().filter("vehicle.*"):
        try:
            if actor.attributes.get("role_name", "") == "hero":
                return actor
        except Exception:
            pass
    return None


def spawn_fixed_hero(world):
    bp = choose_fixed_vehicle_blueprint(world)
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "hero")
    if bp.has_attribute("color"):
        try:
            colors = bp.get_attribute("color").recommended_values
            if colors:
                bp.set_attribute("color", colors[0])
        except Exception:
            pass

    sp = get_spawn_point(world)
    hero = world.try_spawn_actor(bp, sp)
    if hero is None:
        for alt in world.get_map().get_spawn_points():
            hero = world.try_spawn_actor(bp, alt)
            if hero is not None:
                break

    if hero is None:
        raise RuntimeError("❌ Spawn fixed hero failed")

    try:
        hero.set_autopilot(False)
    except Exception:
        pass
    print(f"✅ HERO spawned id={hero.id} blueprint={hero.type_id}")
    return hero


def get_or_spawn_fixed_hero(world):
    hero = get_hero(world)
    if hero is None:
        return spawn_fixed_hero(world)
    if hero.type_id not in FIXED_VEHICLE_CANDIDATES:
        print(f"🔁 Hero exists but not fixed ({hero.type_id}), keeping current hero for compatibility")
    return hero


def attach_driver_view_camera(world, vehicle, w=960, h=540, fov=92):
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    bp.set_attribute("image_size_x", str(w))
    bp.set_attribute("image_size_y", str(h))
    bp.set_attribute("fov", str(fov))

    # Driver / cockpit view position
    tr = carla.Transform(
        carla.Location(x=0.35, y=-0.02, z=1.22),
        carla.Rotation(pitch=0.0, yaw=0.0, roll=0.0),
    )
    cam = world.spawn_actor(bp, tr, attach_to=vehicle)
    print(f"✅ Driver-view camera attached to hero id={vehicle.id}")
    return cam


# ===================== UTILS =====================

def img_to_bgr(img):
    arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
    return arr[:, :, :3]


def speed_kmh(vehicle):
    vel = vehicle.get_velocity()
    mps = math.sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z)
    return mps * 3.6


def nearest_vehicle_m(world, ego, max_r=60.0):
    """Distance to the nearest other vehicle (all directions)."""
    ego_loc = ego.get_location()
    best = None
    for actor in world.get_actors().filter("vehicle.*"):
        if actor.id == ego.id:
            continue
        d = ego_loc.distance(actor.get_location())
        if d <= max_r and (best is None or d < best):
            best = d
    return best


def get_lane_info(world, vehicle):
    """
    Return (current_lane, total_lanes) using CARLA waypoints.

    Convention: lane 1 = rightmost driving lane.
    Falls back to (1, 1) on any error (safest assumption).
    """
    try:
        m  = world.get_map()
        wp = m.get_waypoint(vehicle.get_location(),
                            project_to_road=True,
                            lane_type=carla.LaneType.Driving)
        if wp is None:
            return 1, 1

        # Find rightmost driving lane
        rightmost = wp
        cur = wp
        while True:
            nxt = cur.get_right_lane()
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            cur = nxt
            rightmost = nxt

        # Find leftmost driving lane
        leftmost = wp
        cur = wp
        while True:
            nxt = cur.get_left_lane()
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            cur = nxt
            leftmost = nxt

        # Count total lanes (leftmost → rightmost)
        total = 1
        cur   = leftmost
        while cur.lane_id != rightmost.lane_id:
            nxt = cur.get_right_lane()
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            cur = nxt
            total += 1

        # Current lane index from right (1 = rightmost)
        dist_from_right = 1
        cur = wp
        while cur.lane_id != rightmost.lane_id:
            nxt = cur.get_right_lane()
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            cur = nxt
            dist_from_right += 1

        total           = max(1, total)
        dist_from_right = max(1, min(dist_from_right, total))
        return dist_from_right, total
    except Exception:
        return 1, 1


def right_side_occupied_check(world, ego):
    """
    Conservative check: is any other vehicle within the right-side safety zone?

    Returns (occupied: bool, closest_m: float or None).
    Uses CARLA waypoints to assess lateral lane alignment.
    When in doubt, returns occupied=True (conservative ADAS philosophy).
    """
    try:
        m       = world.get_map()
        ego_tr  = ego.get_transform()
        ego_loc = ego_tr.location
        yaw_rad = math.radians(ego_tr.rotation.yaw)

        # Unit vectors in ego frame
        fwd_x = math.cos(yaw_rad)
        fwd_y = math.sin(yaw_rad)
        # Right-side perpendicular (90° clockwise from forward)
        rgt_x =  math.sin(yaw_rad)
        rgt_y = -math.cos(yaw_rad)

        closest_m  = None
        occupied   = False

        for actor in world.get_actors().filter("vehicle.*"):
            if actor.id == ego.id:
                continue
            loc  = actor.get_location()
            dx   = loc.x - ego_loc.x
            dy   = loc.y - ego_loc.y

            # Longitudinal and lateral components in ego frame
            lon = dx * fwd_x + dy * fwd_y          # + = ahead
            lat = dx * rgt_x + dy * rgt_y          # + = right

            # Check if actor is within the right-side safety box
            in_lon = (-RIGHT_SIDE_REAR_M) <= lon <= RIGHT_SIDE_FRONT_M
            in_lat = 0.5 <= lat <= RIGHT_SIDE_LATERAL_M   # strictly to the right

            if in_lon and in_lat:
                dist = math.sqrt(dx * dx + dy * dy)
                if closest_m is None or dist < closest_m:
                    closest_m = dist
                occupied = True

        return occupied, closest_m
    except Exception:
        # On any perception error → conservatively report occupied
        return True, None


def front_obstacle_present_check(world, ego, threshold_m=FRONT_OBSTACLE_DIST_M):
    """
    Check if any vehicle is directly ahead of ego within threshold_m.
    Uses longitudinal projection in ego's forward direction.
    """
    try:
        ego_tr  = ego.get_transform()
        ego_loc = ego_tr.location
        yaw_rad = math.radians(ego_tr.rotation.yaw)
        fwd_x   = math.cos(yaw_rad)
        fwd_y   = math.sin(yaw_rad)

        for actor in world.get_actors().filter("vehicle.*"):
            if actor.id == ego.id:
                continue
            loc  = actor.get_location()
            dx   = loc.x - ego_loc.x
            dy   = loc.y - ego_loc.y
            lon  = dx * fwd_x + dy * fwd_y           # longitudinal (+ = ahead)
            dist = math.sqrt(dx * dx + dy * dy)

            if 0.5 <= lon <= threshold_m and dist <= threshold_m:
                return True, float(dist)
        return False, None
    except Exception:
        return False, None


def right_lane_free_estimate(world, ego):
    """
    Estimate whether the right lane is free for a lane change.
    This is a conservative safety estimate:
      - right_lane_free = True only when no vehicle detected in the target zone.
      - Perception failures → False (conservative).

    Returns (free: bool, confidence: float 0–1, closest_m: float or None).
    """
    try:
        m  = world.get_map()
        wp = m.get_waypoint(ego.get_location(), project_to_road=True,
                            lane_type=carla.LaneType.Driving)
        if wp is None:
            return False, 0.5, None

        right_wp = wp.get_right_lane()
        if right_wp is None or right_wp.lane_type != carla.LaneType.Driving:
            # No right driving lane → report as "no lane" rather than free
            return False, 1.0, None

        ego_loc = ego.get_location()
        ego_tr  = ego.get_transform()
        yaw_rad = math.radians(ego_tr.rotation.yaw)
        fwd_x   = math.cos(yaw_rad)
        fwd_y   = math.sin(yaw_rad)

        closest_m = None
        occupied  = False

        for actor in world.get_actors().filter("vehicle.*"):
            if actor.id == ego.id:
                continue
            actor_wp = m.get_waypoint(actor.get_location(), project_to_road=True,
                                      lane_type=carla.LaneType.Driving)
            if actor_wp is None:
                continue
            # Same road and right lane?
            same_lane = (
                actor_wp.road_id    == right_wp.road_id and
                actor_wp.section_id == right_wp.section_id and
                actor_wp.lane_id    == right_wp.lane_id
            )
            if not same_lane:
                continue

            loc  = actor.get_location()
            dx   = loc.x - ego_loc.x
            dy   = loc.y - ego_loc.y
            lon  = dx * fwd_x + dy * fwd_y
            dist = math.sqrt(dx * dx + dy * dy)

            # Check longitudinal safety window: rear 10 m to front 25 m
            if (-10.0) <= lon <= 25.0 and dist <= 35.0:
                if closest_m is None or dist < closest_m:
                    closest_m = dist
                occupied = True

        free       = not occupied
        confidence = 1.0 if closest_m is None else min(1.0, (closest_m / RIGHT_LANE_CLEAR_M))
        return free, float(confidence), closest_m
    except Exception:
        # Conservative: unknown → not free
        return False, 0.3, None


def send_jpg(topic, frame_bgr, quality=92):
    ok, jpg = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if ok:
        pub.send_multipart([topic, jpg.tobytes()])


def json_bytes(payload):
    return json.dumps(payload).encode("utf-8")


# ===================== MAIN =====================

def main():
    client, world = connect_to_carla()

    hero           = None
    cam            = None
    current_hero_id = None
    send_interval  = 0.10
    metric_interval = 0.20
    last_frame_t   = 0.0
    last_metric_t  = 0.0

    def cleanup_camera():
        nonlocal cam
        if cam is None:
            return
        try:
            cam.stop()
        except Exception:
            pass
        try:
            cam.destroy()
        except Exception:
            pass
        cam = None

    def on_driver_view(img):
        nonlocal last_frame_t
        now = time.time()
        if now - last_frame_t < send_interval:
            return
        last_frame_t = now
        frame = img_to_bgr(img)

        # Publish on all expected topics for UI compatibility
        send_jpg(b"FRAME_COCKPIT", frame, quality=92)
        send_jpg(b"FRAME_TOP",     frame, quality=92)
        send_jpg(b"FRAME_ROAD",    frame, quality=92)

    try:
        while True:
            fresh_hero = get_hero(world)
            if fresh_hero is None:
                fresh_hero = get_or_spawn_fixed_hero(world)

            hero_changed = (
                fresh_hero is not None and
                (current_hero_id is None or fresh_hero.id != current_hero_id)
            )

            if hero_changed:
                cleanup_camera()
                hero           = fresh_hero
                current_hero_id = hero.id
                cam = attach_driver_view_camera(world, hero, fov=92)
                cam.listen(on_driver_view)

            if hero is not None:
                now = time.time()
                if now - last_metric_t >= metric_interval:
                    last_metric_t = now

                    # --- Core metrics ---
                    dmin               = nearest_vehicle_m(world, hero)
                    curr_lane, tot_lanes = get_lane_info(world, hero)
                    spd                = speed_kmh(hero)

                    # --- Right-lane occupancy (conservative ADAS estimate) ---
                    rl_free, rl_conf, rl_closest = right_lane_free_estimate(world, hero)

                    # --- Right-side lateral zone ---
                    rs_occ, rs_closest = right_side_occupied_check(world, hero)

                    # --- Front obstacle ---
                    front_obs, front_dist = front_obstacle_present_check(world, hero)

                    # --- Right-lane existence ---
                    m      = world.get_map()
                    wp     = m.get_waypoint(hero.get_location(), project_to_road=True,
                                            lane_type=carla.LaneType.Driving)
                    right_lane_exists = False
                    if wp is not None:
                        rwp = wp.get_right_lane()
                        right_lane_exists = (rwp is not None and
                                             rwp.lane_type == carla.LaneType.Driving)

                    # --- Perception confidence ---
                    # 1.0 = fully valid CARLA data; could be lowered if sensors degrade
                    perception_confidence = 1.0 if hero is not None else 0.0

                    payload = {
                        # === Original keys (always present) ===
                        "ego_id":             int(hero.id),
                        "ego_speed_kmh":      float(spd),
                        "nearest_vehicle_m":  None if dmin is None else float(dmin),
                        "camera_mode":        "DRIVER_VIEW",
                        "vehicle_type":       str(hero.type_id),
                        "current_lane":       int(curr_lane),
                        "total_lanes":        int(tot_lanes),
                        # === New ADAS perception keys ===
                        # Right-lane free estimate (conservative; bridge is the truth source)
                        "right_lane_free_estimate":   bool(rl_free),
                        "right_lane_free_confidence": float(rl_conf),
                        "right_lane_closest_m":       None if rl_closest is None else float(rl_closest),
                        # Right-side lateral occupancy
                        "right_side_occupied":        bool(rs_occ),
                        "right_side_closest_m":       None if rs_closest is None else float(rs_closest),
                        # Right-lane structural existence
                        "right_lane_exists":          bool(right_lane_exists),
                        # Front obstacle
                        "front_obstacle_present":     bool(front_obs),
                        "front_obstacle_dist_m":      None if front_dist is None else float(front_dist),
                        # Overall perception quality
                        "perception_confidence":      float(perception_confidence),
                    }
                    pub.send_multipart([b"METRIC", json_bytes(payload)])

            time.sleep(0.05)

    except KeyboardInterrupt:
        print("🛑 Camera publisher stopped by user")
    finally:
        cleanup_camera()
        print("✅ Camera destroyed")


if __name__ == "__main__":
    main()
