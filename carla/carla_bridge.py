import zmq
import json
import time
import math
import carla

ctx = zmq.Context()

sub_cmd = ctx.socket(zmq.SUB)
sub_cmd.bind("tcp://*:5557")
sub_cmd.setsockopt_string(zmq.SUBSCRIBE, "")
print("✅ ZMQ SUB commandes tcp://*:5557")

poller = zmq.Poller()
poller.register(sub_cmd, zmq.POLLIN)

pub_status = ctx.socket(zmq.PUB)
pub_status.bind("tcp://*:5559")
print("✅ ZMQ PUB STATUS tcp://*:5559")

FIXED_VEHICLE_CANDIDATES = [
    "vehicle.tesla.model3",
    "vehicle.lincoln.mkz_2020",
    "vehicle.audi.tt",
    "vehicle.mercedes.coupe",
]
SPAWN_INDEX = 0

# ---------------------------------------------------------------------------
# Automotive-grade speed constants
# ---------------------------------------------------------------------------

TARGET_SLOW_SPEED_KMH = 20.0    # Target speed during KEEP_LANE_SLOWDOWN
MIN_SAFETY_SPEED_KMH  = 14.0    # Minimum speed during lane-change approach
CHANGE_SPEED_KMH      = 16.0    # Speed target during lateral lane change
STOP_SPEED_KMH        = 0.4     # Threshold to declare vehicle stopped

# ---------------------------------------------------------------------------
# Timing constants
# ---------------------------------------------------------------------------

TAKEOVER_DELAY_S  = 1.0     # Grace period before first right-lane check
MIN_MOVE_RIGHT_S  = 3.2     # Minimum time to execute lateral move
APPROACH_TIMEOUT  = 8.0     # Max time allowed for CHANGE_ONE_RIGHT phase
ALIGN_TIMEOUT     = 2.8     # Max time to realign within the new lane
BRAKE_TIMEOUT     = 15.0    # Max braking time before forcing STOPPED_HAZARD

# ---------------------------------------------------------------------------
# Steering constants
# ---------------------------------------------------------------------------

K_STEER  = 1.25
MAX_STEER = 0.48

# ---------------------------------------------------------------------------
# Lane-check clearance zones
# ---------------------------------------------------------------------------

TARGET_LANE_FRONT_CLEAR_M = 20.0
TARGET_LANE_REAR_CLEAR_M  = 10.0


def clamp(x, a, b):
    return max(a, min(b, x))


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


def get_hero_vehicle(world):
    for actor in world.get_actors().filter("vehicle.*"):
        try:
            if actor.attributes.get("role_name", "") == "hero":
                return actor
        except Exception:
            pass
    return None


def destroy_attached_sensors(world, vehicle):
    for actor in world.get_actors().filter("sensor.*"):
        try:
            parent = actor.parent
            if parent is not None and parent.id == vehicle.id:
                actor.destroy()
        except Exception:
            pass


def destroy_vehicle_if_exists(world, vehicle):
    if vehicle is None:
        return
    try:
        destroy_attached_sensors(world, vehicle)
    except Exception:
        pass
    try:
        vehicle.destroy()
    except Exception:
        pass


def spawn_fixed_hero_vehicle(world, spawn_index=SPAWN_INDEX):
    bp = choose_fixed_vehicle_blueprint(world)
    if bp.has_attribute("role_name"):
        bp.set_attribute("role_name", "hero")
    if bp.has_attribute("color"):
        try:
            vals = bp.get_attribute("color").recommended_values
            if vals:
                bp.set_attribute("color", vals[0])
        except Exception:
            pass

    sp      = get_spawn_point(world, spawn_index)
    vehicle = world.try_spawn_actor(bp, sp)
    if vehicle is None:
        old = get_hero_vehicle(world)
        destroy_vehicle_if_exists(world, old)
        time.sleep(0.3)
        vehicle = world.try_spawn_actor(bp, sp)

    if vehicle is None:
        for sp2 in world.get_map().get_spawn_points():
            vehicle = world.try_spawn_actor(bp, sp2)
            if vehicle is not None:
                break

    if vehicle is None:
        raise RuntimeError("❌ Spawn fixed HERO failed")

    try:
        vehicle.set_autopilot(False)
    except Exception:
        pass
    vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0, steer=0.0, hand_brake=False))
    print(f"✅ HERO fixed vehicle spawned id={vehicle.id} blueprint={vehicle.type_id}")
    return vehicle


def ensure_fixed_hero(world):
    hero = get_hero_vehicle(world)
    if hero is None:
        return spawn_fixed_hero_vehicle(world)
    if hero.type_id not in FIXED_VEHICLE_CANDIDATES:
        print(f"🔁 Replacing random hero {hero.type_id} with fixed vehicle")
        destroy_vehicle_if_exists(world, hero)
        time.sleep(0.3)
        return spawn_fixed_hero_vehicle(world)
    return hero


def speed_kmh(vehicle):
    vel = vehicle.get_velocity()
    return math.sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z) * 3.6


def set_hazard(vehicle, enable):
    """Set or clear hazard (both blinkers) lights."""
    try:
        state = vehicle.get_light_state()
        if enable:
            state |= carla.VehicleLightState.LeftBlinker
            state |= carla.VehicleLightState.RightBlinker
        else:
            state &= ~carla.VehicleLightState.LeftBlinker
            state &= ~carla.VehicleLightState.RightBlinker
        vehicle.set_light_state(carla.VehicleLightState(state))
    except Exception:
        pass


def angle_diff_deg(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def compute_steer_to_target(vehicle, target_location):
    tr  = vehicle.get_transform()
    loc = tr.location
    yaw = math.radians(tr.rotation.yaw)
    fx  = math.cos(yaw)
    fy  = math.sin(yaw)
    dx  = target_location.x - loc.x
    dy  = target_location.y - loc.y
    norm = math.sqrt(dx * dx + dy * dy) + 1e-6
    dx  /= norm
    dy  /= norm
    dot   = fx * dx + fy * dy
    cross = fx * dy - fy * dx
    ang   = math.atan2(cross, dot)
    return float(clamp(K_STEER * ang, -MAX_STEER, MAX_STEER))


def waypoint_for_vehicle(map_obj, vehicle):
    try:
        return map_obj.get_waypoint(vehicle.get_location(),
                                    project_to_road=True,
                                    lane_type=carla.LaneType.Driving)
    except Exception:
        return None


def longitudinal_distance_from_wp(ref_wp, other_location):
    dx  = other_location.x - ref_wp.transform.location.x
    dy  = other_location.y - ref_wp.transform.location.y
    yaw = math.radians(ref_wp.transform.rotation.yaw)
    return dx * math.cos(yaw) + dy * math.sin(yaw)


def vehicle_in_target_lane(world, ego, target_wp,
                            front_clear_m=TARGET_LANE_FRONT_CLEAR_M,
                            rear_clear_m=TARGET_LANE_REAR_CLEAR_M):
    """Check for vehicles in the target lane within the safety window."""
    if target_wp is None:
        return False, None
    best_abs  = None
    best_dist = None
    m = world.get_map()
    for actor in world.get_actors().filter("vehicle.*"):
        if actor.id == ego.id:
            continue
        wp = waypoint_for_vehicle(m, actor)
        if wp is None:
            continue
        same_lane = (
            wp.road_id    == target_wp.road_id and
            wp.section_id == target_wp.section_id and
            wp.lane_id    == target_wp.lane_id
        )
        if not same_lane:
            continue
        signed_d = longitudinal_distance_from_wp(target_wp, actor.get_location())
        if (-rear_clear_m) <= signed_d <= front_clear_m:
            abs_d = abs(signed_d)
            if best_abs is None or abs_d < best_abs:
                best_abs  = abs_d
                best_dist = float(abs_d)
    return (best_dist is not None), best_dist


def publish_status(mode, phase, hazard_on, speed_kmh_value, vehicle=None,
                   message="", right_lane_free=None, right_lane_exists=None,
                   stopped=False, current_lane=1, total_lanes=1,
                   lane_change_done=False,
                   # New ADAS fields
                   lane_change_in_progress=False,
                   braking_in_progress=False,
                   perception_confidence=1.0,
                   drowsiness_confirmed=False):
    """
    Publish bridge status to GUI (ZMQ PUB tcp://*:5559).
    All new fields are additive and backward-compatible.
    """
    msg = {
        # --- Existing fields ---
        "mode":                    mode,
        "action":                  mode,
        "phase":                   phase,
        "hazard":                  bool(hazard_on),
        "speed_kmh":               float(speed_kmh_value),
        "message":                 message,
        "right_lane_free":         right_lane_free,
        "right_lane_exists":       right_lane_exists,
        "stopped":                 bool(stopped),
        "current_lane":            int(current_lane),
        "total_lanes":             int(total_lanes),
        "lane_change_done":        bool(lane_change_done),
        "vehicle_id":              None if vehicle is None else int(vehicle.id),
        "vehicle_type":            None if vehicle is None else str(vehicle.type_id),
        "ts":                      time.time(),
        # --- New ADAS status fields ---
        "lane_change_in_progress": bool(lane_change_in_progress),
        "braking_in_progress":     bool(braking_in_progress),
        "perception_confidence":   float(perception_confidence),
        "drowsiness_confirmed":    bool(drowsiness_confirmed),
    }
    try:
        pub_status.send_string(json.dumps(msg))
    except Exception:
        pass


class SafeStopController:
    """
    Autonomous safe-stop controller for drowsiness ADAS.

    Sequence:
      KEEP_LANE_SLOWDOWN → CHECK_RIGHT_LANE → CHANGE_ONE_RIGHT
        → ALIGN_IN_LANE → (repeat if needed) → GRADUAL_BRAKE → STOPPED_HAZARD

    Design principles:
    - Never steer aggressively (MAX_STEER = 0.48)
    - Never brake violently unless already in GRADUAL_BRAKE
    - Always check lane occupancy before starting lateral move
    - Re-verify continuously; if blocked: wait in keep-lane + slow down
    - Progressive braking ramp: speed-proportional, strictly monotone
    """

    def __init__(self, world, vehicle):
        self.world   = world
        self.map     = world.get_map()
        self.vehicle = vehicle
        self.reset("Mode manuel")

    def set_vehicle(self, vehicle):
        self.vehicle = vehicle

    def reset(self, message="Mode manuel"):
        self.active                 = False
        self.phase                  = "IDLE"
        self.t0                     = 0.0
        self.target_wp              = None
        self.target_lane_key        = None
        self.completed_lane_changes = 0
        self.message                = message
        self.lane_change_just_done  = False
        # Per-step state flags (exposed to main loop)
        self.lane_change_in_progress = False
        self.braking_in_progress     = False

    def start(self):
        self.active                  = True
        self.phase                   = "KEEP_LANE_SLOWDOWN"
        self.t0                      = time.time()
        self.target_wp               = None
        self.target_lane_key         = None
        self.completed_lane_changes  = 0
        self.lane_change_just_done   = False
        self.lane_change_in_progress = False
        self.braking_in_progress     = False
        self.message = (
            "AUTOPILOT sécurité activé : ralentissement, "
            "puis déplacement progressif vers la voie la plus à droite"
        )

    # ------------------------------------------------------------------
    # Internal navigation helpers
    # ------------------------------------------------------------------

    def _current_wp(self):
        return waypoint_for_vehicle(self.map, self.vehicle)

    def _right_driving_lane(self):
        """Return the next driving waypoint to the right, or None."""
        cur = self._current_wp()
        if cur is None:
            return None
        right = cur.get_right_lane()
        while right is not None and right.lane_type != carla.LaneType.Driving:
            right = right.get_right_lane()
        return right

    def _right_lane_exists(self):
        return self._right_driving_lane() is not None

    def _target_right_wp_ahead(self, dist_ahead=26.0):
        right = self._right_driving_lane()
        if right is None:
            return None
        nxt = right.next(dist_ahead)
        target = nxt[0] if nxt else right
        self.target_lane_key = (target.road_id, target.section_id, target.lane_id)
        return target

    def _right_lane_is_free(self):
        """
        Check that the right lane is clear within the safety window.
        Returns (free: bool, closest_dist_m: float or None).
        """
        target = self._target_right_wp_ahead(dist_ahead=24.0)
        if target is None:
            return False, None
        blocked, closest = vehicle_in_target_lane(self.world, self.vehicle, target)
        return (not blocked), closest

    def _speed_control(self, current_speed, target_speed, min_throttle=0.12):
        """
        Simple proportional speed controller.
        Returns (throttle, brake) tuple.
        """
        err = target_speed - current_speed
        if err >= 0:
            throttle = clamp(min_throttle + 0.03 * err, 0.0, 0.40)
            brake    = 0.0
        else:
            throttle = 0.0
            brake    = clamp(0.055 * (-err), 0.0, 0.45)
        return float(throttle), float(brake)

    def _in_target_lane(self):
        cur = self._current_wp()
        return (
            cur is not None and self.target_lane_key is not None and
            (cur.road_id, cur.section_id, cur.lane_id) == self.target_lane_key
        )

    # ------------------------------------------------------------------
    # Step — called every cycle when AUTOPILOT is active
    # ------------------------------------------------------------------

    def step(self):
        if not self.active or self.vehicle is None:
            return

        now = time.time()
        dt  = now - self.t0
        sp  = speed_kmh(self.vehicle)

        # Hazard lights always on during safety sequence
        set_hazard(self.vehicle, True)

        # Update per-step flags for status publishing
        self.lane_change_in_progress = self.phase in ("CHANGE_ONE_RIGHT", "ALIGN_IN_LANE")
        self.braking_in_progress     = self.phase in ("GRADUAL_BRAKE",)

        # ------------------------------------------------------------------
        if self.phase == "KEEP_LANE_SLOWDOWN":
            # Hold lane at safety speed, then check right lane
            self.message = (
                "AUTOPILOT sécurité : maintien de voie et réduction de vitesse"
            )
            target    = max(TARGET_SLOW_SPEED_KMH, 12.0 if sp < 1.0 else MIN_SAFETY_SPEED_KMH)
            throttle, brake = self._speed_control(sp, target, min_throttle=0.18)
            self.vehicle.apply_control(
                carla.VehicleControl(throttle=throttle, brake=brake,
                                     steer=0.0, hand_brake=False)
            )
            if dt >= TAKEOVER_DELAY_S:
                self.phase = "CHECK_RIGHT_LANE"
                self.t0    = time.time()

        # ------------------------------------------------------------------
        elif self.phase == "CHECK_RIGHT_LANE":
            # Evaluate whether a safe right-lane change can be executed
            right_lane = self._right_driving_lane()

            if right_lane is None:
                # No more driving lanes to the right → start braking
                self.message = (
                    f"Voie la plus à droite atteinte après "
                    f"{self.completed_lane_changes} changement(s) — freinage final"
                )
                self.phase = "GRADUAL_BRAKE"
                self.t0    = time.time()
                return

            lane_free, closest = self._right_lane_is_free()
            if not lane_free:
                # Right lane occupied → keep lane and re-check next cycle
                msg_dist  = "?" if closest is None else f"{closest:.1f} m"
                self.message = (
                    f"Voie droite occupée (véhicule à {msg_dist}) : "
                    "maintien de voie — re-vérification"
                )
                throttle, brake = self._speed_control(
                    sp, max(MIN_SAFETY_SPEED_KMH, 12.0), min_throttle=0.16
                )
                self.vehicle.apply_control(
                    carla.VehicleControl(throttle=throttle, brake=max(brake, 0.04),
                                         steer=0.0, hand_brake=False)
                )
                return

            # Right lane free → compute target waypoint and start lateral move
            self.target_wp = self._target_right_wp_ahead(dist_ahead=28.0)
            self.phase     = "CHANGE_ONE_RIGHT"
            self.t0        = time.time()
            self.message   = (
                f"Voie droite libre — démarrage du changement de voie "
                f"(étape {self.completed_lane_changes + 1})"
            )

        # ------------------------------------------------------------------
        elif self.phase == "CHANGE_ONE_RIGHT":
            # Execute the lateral lane change toward the right
            if self.target_wp is None:
                self.target_wp = self._target_right_wp_ahead(dist_ahead=28.0)
                if self.target_wp is None:
                    self.phase = "GRADUAL_BRAKE"
                    self.t0    = time.time()
                    return

            steer = compute_steer_to_target(self.vehicle, self.target_wp.transform.location)
            throttle, brake = self._speed_control(sp, CHANGE_SPEED_KMH, min_throttle=0.22)
            # Clamp braking during lane change — avoid hard deceleration mid-maneuver
            brake = min(brake, 0.10)
            self.vehicle.apply_control(
                carla.VehicleControl(throttle=throttle, brake=brake,
                                     steer=steer, hand_brake=False)
            )

            moved_enough = (now - self.t0) >= MIN_MOVE_RIGHT_S
            timed_out    = (now - self.t0) >= APPROACH_TIMEOUT

            if (moved_enough and self._in_target_lane()) or timed_out:
                if self._in_target_lane():
                    self.completed_lane_changes += 1
                self.phase   = "ALIGN_IN_LANE"
                self.t0      = time.time()
                self.message = (
                    f"Alignement dans la nouvelle voie "
                    f"({self.completed_lane_changes} changement(s) réussi(s))"
                )

        # ------------------------------------------------------------------
        elif self.phase == "ALIGN_IN_LANE":
            # Correct heading to match lane direction
            cur = self._current_wp()
            if cur is None:
                self.phase = "GRADUAL_BRAKE"
                self.t0    = time.time()
                return

            yaw_err = angle_diff_deg(cur.transform.rotation.yaw,
                                     self.vehicle.get_transform().rotation.yaw)
            steer = clamp(yaw_err / 35.0, -0.20, 0.20)
            throttle, brake = self._speed_control(
                sp, max(MIN_SAFETY_SPEED_KMH, 12.0), min_throttle=0.12
            )
            brake = max(brake, 0.02)
            self.vehicle.apply_control(
                carla.VehicleControl(throttle=throttle, brake=brake,
                                     steer=steer, hand_brake=False)
            )

            aligned  = abs(yaw_err) < 4.5
            timed_out = (now - self.t0) >= ALIGN_TIMEOUT

            if aligned or timed_out:
                self.lane_change_just_done = True
                if self._right_lane_exists():
                    # Another lane exists to the right → go check it
                    self.phase   = "CHECK_RIGHT_LANE"
                    self.t0      = time.time()
                    self.message = "Alignement terminé — nouvelle voie à droite détectée"
                else:
                    # Rightmost lane reached → start braking
                    self.phase   = "GRADUAL_BRAKE"
                    self.t0      = time.time()
                    self.message = "Voie la plus à droite atteinte — freinage progressif"

        # ------------------------------------------------------------------
        elif self.phase == "GRADUAL_BRAKE":
            # Speed-proportional progressive braking (automotive-grade ramp)
            self.message = "Freinage progressif vers arrêt complet"

            if sp > 60:
                brake_val = 0.10    # Very gentle initial decel at high speed
            elif sp > 40:
                brake_val = 0.18
            elif sp > 25:
                brake_val = 0.28
            elif sp > 16:
                brake_val = 0.38
            elif sp > 10:
                brake_val = 0.52
            elif sp > 5:
                brake_val = 0.68
            elif sp > 2:
                brake_val = 0.82
            else:
                brake_val = 0.97    # Final stop hold

            self.vehicle.apply_control(
                carla.VehicleControl(throttle=0.0, brake=brake_val,
                                     steer=0.0, hand_brake=False)
            )

            if sp <= STOP_SPEED_KMH or dt >= BRAKE_TIMEOUT:
                self.phase   = "STOPPED_HAZARD"
                self.t0      = time.time()
                self.message = "Arrêt complet sécurisé — feux de détresse actifs"

        # ------------------------------------------------------------------
        elif self.phase == "STOPPED_HAZARD":
            # Vehicle fully stopped — hold with full brake + handbrake
            self.vehicle.apply_control(
                carla.VehicleControl(throttle=0.0, brake=1.0,
                                     steer=0.0, hand_brake=True)
            )
            set_hazard(self.vehicle, True)
            self.message = "Arrêt complet sécurisé — en attente conducteur"


def handle_reset_scene(world, controller):
    """Cleanly reset the CARLA scene and return fresh hero vehicle."""
    hero = get_hero_vehicle(world)
    destroy_vehicle_if_exists(world, hero)
    time.sleep(0.5)
    hero = spawn_fixed_hero_vehicle(world)
    controller.set_vehicle(hero)
    controller.reset(message="Scène réinitialisée - mode manuel")
    return hero


def get_lane_info(world, vehicle):
    """
    Return (current_lane, total_lanes) for the ego vehicle.
    Convention: lane 1 = rightmost driving lane.
    Falls back to (1, 1) on any error.
    """
    try:
        m  = world.get_map()
        wp = m.get_waypoint(vehicle.get_location(),
                            project_to_road=True,
                            lane_type=carla.LaneType.Driving)
        if wp is None:
            return 1, 1

        right    = wp
        rightmost = wp
        while True:
            nxt = right.get_right_lane()
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            right = nxt
            rightmost = nxt

        left = wp
        while True:
            nxt = left.get_left_lane()
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            left = nxt

        total = 1
        cur   = left
        while cur.lane_id != rightmost.lane_id:
            nxt = cur.get_right_lane()
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            cur = nxt
            total += 1

        dist_from_right = 1
        cur = wp
        while cur.lane_id != rightmost.lane_id:
            nxt = cur.get_right_lane()
            if nxt is None or nxt.lane_type != carla.LaneType.Driving:
                break
            cur = nxt
            dist_from_right += 1

        return max(1, dist_from_right), max(1, total)
    except Exception:
        return 1, 1


def main():
    client, world = connect_to_carla()
    vehicle       = ensure_fixed_hero(world)

    controller = SafeStopController(world, vehicle)
    controller.reset(message="Mode manuel : le conducteur contrôle la voiture")

    mode                  = "MANUAL"
    last_pub              = 0.0
    manual_control_state  = {
        "throttle": 0.0, "steer": 0.0, "brake": 0.0,
        "reverse": False, "hand_brake": False
    }
    # Track last drowsiness confirmation status received from GUI
    drowsiness_confirmed_last = False

    try:
        vehicle.set_autopilot(False)
    except Exception:
        pass

    print("🎮 Start in MANUAL mode")
    print("📩 Commands: BRAKE | SAFE_STOP | MANUAL_MODE | RESUME | RESET_SCENE | MANUAL_CONTROL")

    while True:
        try:
            socks = dict(poller.poll(timeout=10))
            if sub_cmd in socks and socks[sub_cmd] == zmq.POLLIN:
                data   = json.loads(sub_cmd.recv_string())
                action = str(data.get("action", "")).upper().strip()

                if action in ("BRAKE", "SAFE_STOP"):
                    # Drowsiness confirmed — switch to AUTOPILOT safety mode
                    mode = "AUTOPILOT"
                    try:
                        vehicle.set_autopilot(False)
                    except Exception:
                        pass
                    controller.set_vehicle(vehicle)
                    controller.start()
                    drowsiness_confirmed_last = bool(data.get("drowsiness_confirmed", True))
                    print("🛑 Safety takeover: AUTOPILOT activated")

                elif action in ("MANUAL_MODE", "RESUME"):
                    mode = "MANUAL"
                    controller.reset(message="Mode manuel")
                    set_hazard(vehicle, False)
                    drowsiness_confirmed_last = False
                    try:
                        vehicle.set_autopilot(False)
                    except Exception:
                        pass
                    manual_control_state = {
                        "throttle": 0.0, "steer": 0.0, "brake": 0.0,
                        "reverse": False, "hand_brake": False
                    }
                    vehicle.apply_control(
                        carla.VehicleControl(throttle=0.0, brake=0.0, steer=0.0,
                                             reverse=False, hand_brake=False)
                    )
                    print("🎮 Manual mode enabled")

                elif action == "MANUAL_CONTROL":
                    if mode != "AUTOPILOT":
                        manual_control_state["throttle"]   = float(clamp(float(data.get("throttle",   0.0)), 0.0,  1.0))
                        manual_control_state["steer"]      = float(clamp(float(data.get("steer",      0.0)), -1.0, 1.0))
                        manual_control_state["brake"]      = float(clamp(float(data.get("brake",      0.0)), 0.0,  1.0))
                        manual_control_state["reverse"]    = bool(data.get("reverse",    False))
                        manual_control_state["hand_brake"] = bool(data.get("hand_brake", False))

                elif action == "RESET_SCENE":
                    mode    = "MANUAL"
                    vehicle = handle_reset_scene(world, controller)
                    drowsiness_confirmed_last = False
                    manual_control_state = {
                        "throttle": 0.0, "steer": 0.0, "brake": 0.0,
                        "reverse": False, "hand_brake": False
                    }
                    print("🔁 Scene reset done")

            # --- Hero vehicle refresh (handles external respawns) ---
            latest_hero = get_hero_vehicle(world)
            if latest_hero is not None and latest_hero.id != vehicle.id:
                vehicle = latest_hero
                controller.set_vehicle(vehicle)

            # --- Vehicle control ---
            if mode == "AUTOPILOT":
                controller.step()
            else:
                set_hazard(vehicle, False)
                vehicle.apply_control(carla.VehicleControl(
                    throttle=float(manual_control_state["throttle"]),
                    steer=float(manual_control_state["steer"]),
                    brake=float(manual_control_state["brake"]),
                    reverse=bool(manual_control_state["reverse"]),
                    hand_brake=bool(manual_control_state["hand_brake"]),
                ))

            # --- Status publishing at ~10 Hz ---
            now = time.time()
            if now - last_pub >= 0.10:
                last_pub = now

                right_lane_exists = controller._right_lane_exists() if vehicle is not None else None
                if vehicle is not None and right_lane_exists:
                    right_lane_free, _ = controller._right_lane_is_free()
                else:
                    right_lane_free = None

                phase         = controller.phase if mode == "AUTOPILOT" else "NORMAL_MANUAL"
                curr_lane, tot_lanes = get_lane_info(world, vehicle) if vehicle is not None else (1, 1)

                lane_chg_done = controller.lane_change_just_done
                if lane_chg_done:
                    controller.lane_change_just_done = False

                publish_status(
                    mode=mode,
                    phase=phase,
                    hazard_on=(mode == "AUTOPILOT"),
                    speed_kmh_value=speed_kmh(vehicle) if vehicle is not None else 0.0,
                    vehicle=vehicle,
                    message=controller.message,
                    right_lane_free=right_lane_free,
                    right_lane_exists=right_lane_exists,
                    stopped=(controller.phase == "STOPPED_HAZARD"),
                    current_lane=curr_lane,
                    total_lanes=tot_lanes,
                    lane_change_done=lane_chg_done,
                    # New ADAS fields
                    lane_change_in_progress=controller.lane_change_in_progress,
                    braking_in_progress=controller.braking_in_progress,
                    perception_confidence=1.0,
                    drowsiness_confirmed=drowsiness_confirmed_last,
                )

        except KeyboardInterrupt:
            print("🛑 Stopped by user")
            break
        except Exception as e:
            print("💥", e)
            time.sleep(0.2)


if __name__ == "__main__":
    main()
