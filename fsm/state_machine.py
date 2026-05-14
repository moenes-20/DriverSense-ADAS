import time


class FSM:
    """
    ADAS Drowsiness Safe-Stop FSM — automotive-grade decision brain.

    States
    ------
    NORMAL
        Driver is awake. System in MANUAL mode. No action required.

    DROWSINESS_SUSPECTED
        Eyes closed or score elevated for >= 2 s but < 5 s.
        System remains in MANUAL mode.  Driver can still recover.

    DROWSINESS_CONFIRMED_ALERT
        Drowsiness confirmed after 5 continuous seconds of strong evidence.
        System switches to AUTOPILOT.  Short alert countdown (if alert_seconds > 0).

    KEEP_LANE_SLOWDOWN
        Safety takeover commenced.  Vehicle slows to safety speed in current lane.
        Transitions to CHECK_RIGHT_LANE unless already on rightmost lane.

    CHECK_RIGHT_LANE
        Evaluate whether a safe right-lane change is possible.
        If safe: transition to CHANGE_ONE_LANE_RIGHT.
        If unsafe: increment failure counter and return to KEEP_LANE_SLOWDOWN.
        After too many failures (or emergency): fallback GRADUAL_BRAKE.

    CHANGE_ONE_LANE_RIGHT
        Execute exactly one lane change to the right (e.g. lane 3→2 or lane 2→1).
        Waits for lane_change_done signal from bridge.
        After completion: REPEAT_TO_RIGHTMOST or GRADUAL_BRAKE.

    REPEAT_TO_RIGHTMOST
        Another right lane still exists after the last change.
        Loop back to CHECK_RIGHT_LANE until lane 1 reached.

    GRADUAL_BRAKE
        Rightmost lane reached (or fallback triggered).
        Progressive braking until stopped.

    STOPPED_HAZARD
        Vehicle fully stopped. Hazard lights on.
        System waits here until driver recovers or operator resets.

    Lane convention
    ---------------
    lane 1 = rightmost lane
    lane 2 = middle lane
    lane 3 = leftmost lane (3-lane road)

    Safe-stop sequence
    ------------------
    lane 3 → lane 2 → lane 1 → GRADUAL_BRAKE → STOPPED_HAZARD
    lane 2 → lane 1 → GRADUAL_BRAKE → STOPPED_HAZARD
    lane 1 → GRADUAL_BRAKE → STOPPED_HAZARD (no lane change needed)
    """

    SAFETY_STATES = {
        "KEEP_LANE_SLOWDOWN",
        "CHECK_RIGHT_LANE",
        "CHANGE_ONE_LANE_RIGHT",
        "REPEAT_TO_RIGHTMOST",
        "GRADUAL_BRAKE",
        "STOPPED_HAZARD",
    }

    def __init__(
        self,
        suspect_closed_s=2.0,
        confirm_closed_s=5.0,
        alert_seconds=2.0,
        min_stop_distance_m=2.0,
        min_perception_confidence=0.60,
    ):
        self.state                   = "NORMAL"
        self.suspect_closed_s        = float(suspect_closed_s)
        self.confirm_closed_s        = float(confirm_closed_s)
        self.alert_seconds           = float(alert_seconds)
        self.min_stop_distance_m     = float(min_stop_distance_m)
        self.min_perception_confidence = float(min_perception_confidence)
        self.alert_start_t           = None
        self.last_bridge_action      = None

        # Control mode: MANUAL before takeover, AUTOPILOT during safety sequence.
        # Returns to MANUAL only after a full reset().
        self.control_mode = "MANUAL"

        # Failure counter for CHECK_RIGHT_LANE attempts.
        # Reset when: lane change succeeds / full reset / return to NORMAL.
        self.right_check_fail_count = 0

    def _now(self):
        return time.time()

    def reset(self):
        """Full state reset — call on scene reset or driver recovery."""
        self.state                  = "NORMAL"
        self.alert_start_t          = None
        self.last_bridge_action     = None
        self.right_check_fail_count = 0
        self.control_mode           = "MANUAL"

    # ------------------------------------------------------------------
    # Internal info dict builder
    # ------------------------------------------------------------------

    def _make_info(self, **kwargs):
        info = {
            # --- Drowsiness ---
            "drowsiness_suspected":       False,
            "drowsiness_confirmed":       False,
            "drowsiness_confidence":      0.0,
            "detection_reliable":         True,
            # --- Timing ---
            "countdown_s":                None,
            "eyes_closed_sec":            0.0,
            "both_eyes_closed":           False,
            # --- Score ---
            "nearest_vehicle_m":          None,
            "ego_speed_kmh":              0.0,
            # --- Perception ---
            "right_lane_detected":        True,
            "right_lane_free":            False,
            "obstacle_detected":          False,
            "perception_confidence":      1.0,
            "vehicle_stable":             True,
            "min_stop_distance_m":        float(self.min_stop_distance_m),
            # --- Lane-aware ---
            "current_lane":               1,
            "total_lanes":                1,
            "right_lane_exists":          False,
            "rightmost_lane_reached":     True,     # True = already on lane 1
            "rightmost_lane_reached_inferred": True, # backward-compat alias
            "lane_change_allowed":        False,
            "lane_change_in_progress":    False,    # True during CHANGE_ONE_LANE_RIGHT
            "braking_in_progress":        False,    # True during GRADUAL_BRAKE
            "right_check_fail_count":     self.right_check_fail_count,
            "fallback_stop_allowed":      False,
            "fallback_stop_triggered":    False,
            "safe_stop_on_current_lane":  False,
            "emergency_stop_required":    False,
            # --- Control ---
            "control_mode":               self.control_mode,
            "autopilot_requested":        self.control_mode == "AUTOPILOT",
            "safety_process_active":      self.state in self.SAFETY_STATES,
            "security_mode_requested":    False,
            "bridge_action":              None,
            # --- Recovery ---
            "recovered":                  False,
            # --- Decision reason ---
            "why":                        "",
            # --- Timeline flags (one per state, for UI progress display) ---
            "timeline": {
                "normal":             False,
                "suspected":          False,
                "confirmed_alert":    False,
                "keep_lane_slowdown": False,
                "check_right_lane":   False,
                "change_right":       False,
                "repeat_to_rightmost": False,
                "gradual_brake":      False,
                "stopped_hazard":     False,
            },
        }
        info.update(kwargs)
        return info

    # ------------------------------------------------------------------
    # Main update — called every GUI tick (~100 ms)
    # ------------------------------------------------------------------

    def update(
        self,
        drowsy_score,
        right_lane_free,
        nearest_vehicle_m=None,
        ego_speed_kmh=0.0,
        eyes_closed_sec=0.0,
        both_eyes_closed=False,
        right_lane_detected=True,
        obstacle_detected=False,
        perception_confidence=1.0,
        vehicle_stable=True,
        lane_change_done=False,
        rightmost_lane_reached=False,
        stopped=False,
        # Lane-aware parameters (safe defaults for backward compat)
        current_lane=1,
        total_lanes=1,
        safe_stop_on_current_lane=False,
        max_right_checks=5,
        right_check_attempt=None,       # optional external override of fail counter
        emergency_stop_required=False,
        # New: detector-provided confirmation flags (optional)
        drowsiness_suspected_flag=False,  # from detector.update()["drowsiness_suspected"]
        drowsiness_confirmed_flag=False,  # from detector.update()["drowsiness_confirmed"]
        drowsiness_confidence=0.0,
        detection_reliable=True,
    ):
        # ------------------------------------------------------------------ #
        # PRE-COMPUTATIONS
        # ------------------------------------------------------------------ #

        # Distance safety check
        dist_ok = (nearest_vehicle_m is None) or (nearest_vehicle_m >= self.min_stop_distance_m)

        # --- Drowsiness classification ---
        # Accept both the legacy timer-based approach AND the new detector flags.
        # Detector flags take precedence when detection is reliable.
        if detection_reliable and (drowsiness_suspected_flag or drowsiness_confirmed_flag):
            # Use the richer detector output
            suspect   = bool(drowsiness_suspected_flag)
            confirmed = bool(drowsiness_confirmed_flag)
        else:
            # Fallback: legacy timer-based logic (always safe)
            suspect   = bool(both_eyes_closed) and (float(eyes_closed_sec) >= self.suspect_closed_s)
            confirmed = bool(both_eyes_closed) and (float(eyes_closed_sec) >= self.confirm_closed_s)

        # Recovery: score well below threshold AND eyes open
        recovered = (float(drowsy_score) < 35.0) and (not bool(both_eyes_closed))

        # Perception quality gate
        perception_ok = float(perception_confidence) >= self.min_perception_confidence

        # Lane position deduction
        # rightmost = lane 1, or only one lane on road
        rightmost_inferred = (int(current_lane) <= 1) or (int(total_lanes) <= 1)
        # Caller may explicitly confirm or infer it
        rightmost_reached_effective = bool(rightmost_lane_reached) or rightmost_inferred

        # Right lane exists only if we are not already on the rightmost lane
        right_lane_exists = (int(current_lane) > 1) and (int(total_lanes) > 1)

        # External fail-counter override (optional)
        if right_check_attempt is not None:
            self.right_check_fail_count = int(right_check_attempt)

        # Fallback stop eligibility
        fallback_allowed  = bool(safe_stop_on_current_lane)
        fallback_triggered = (
            fallback_allowed
            and (
                self.right_check_fail_count >= int(max_right_checks)
                or bool(emergency_stop_required)
                or not perception_ok
            )
        )

        # ---- Safe lane-change gate (all conditions must be True) ----
        lane_change_allowed = all([
            # System is in takeover mode or drowsiness is confirmed
            confirmed or self.state in self.SAFETY_STATES or self.state == "DROWSINESS_CONFIRMED_ALERT",
            bool(right_lane_detected),         # right lane physically detected
            bool(right_lane_free),             # right lane not occupied
            not bool(obstacle_detected),       # no obstacle
            perception_ok,                     # perception confidence acceptable
            bool(vehicle_stable),              # ego vehicle stable
            dist_ok,                           # safe following distance
            right_lane_exists,                 # a right driving lane actually exists
        ])

        # ------------------------------------------------------------------ #
        # BUILD INFO DICT
        # ------------------------------------------------------------------ #
        info = self._make_info(
            drowsiness_suspected=bool(suspect),
            drowsiness_confirmed=bool(confirmed),
            drowsiness_confidence=float(drowsiness_confidence),
            detection_reliable=bool(detection_reliable),
            lane_change_allowed=bool(lane_change_allowed),
            recovered=bool(recovered),
            nearest_vehicle_m=nearest_vehicle_m,
            ego_speed_kmh=float(ego_speed_kmh),
            eyes_closed_sec=float(eyes_closed_sec),
            both_eyes_closed=bool(both_eyes_closed),
            right_lane_detected=bool(right_lane_detected),
            right_lane_free=bool(right_lane_free),
            obstacle_detected=bool(obstacle_detected),
            perception_confidence=float(perception_confidence),
            vehicle_stable=bool(vehicle_stable),
            min_stop_distance_m=float(self.min_stop_distance_m),
            # Lane-aware
            current_lane=int(current_lane),
            total_lanes=int(total_lanes),
            right_lane_exists=bool(right_lane_exists),
            rightmost_lane_reached=bool(rightmost_reached_effective),
            rightmost_lane_reached_inferred=bool(rightmost_inferred),  # backward compat
            right_check_fail_count=self.right_check_fail_count,
            fallback_stop_allowed=bool(fallback_allowed),
            fallback_stop_triggered=bool(fallback_triggered),
            safe_stop_on_current_lane=bool(safe_stop_on_current_lane),
            emergency_stop_required=bool(emergency_stop_required),
        )

        # ------------------------------------------------------------------ #
        # STATE MACHINE
        # ------------------------------------------------------------------ #

        # ------ 1) NORMAL ------
        if self.state == "NORMAL":
            info["timeline"]["normal"] = True
            if suspect:
                self.state = "DROWSINESS_SUSPECTED"
                info["why"] = (
                    f"Somnolence suspectée : yeux fermés {eyes_closed_sec:.1f}s "
                    f"(seuil {self.suspect_closed_s:.0f}s)"
                )
            else:
                self.right_check_fail_count = 0   # reset counter in normal driving
                info["why"] = "Conduite normale — conducteur éveillé"

        # ------ 2) DROWSINESS_SUSPECTED ------
        elif self.state == "DROWSINESS_SUSPECTED":
            info["timeline"]["suspected"] = True
            if recovered:
                self.reset()
                info["why"] = "Conducteur réveillé — retour à l'état normal"
            elif confirmed:
                self.state      = "DROWSINESS_CONFIRMED_ALERT"
                self.alert_start_t = self._now()
                info["why"] = (
                    f"Somnolence CONFIRMÉE après {eyes_closed_sec:.1f}s "
                    f"(confiance {drowsiness_confidence*100:.0f}%) — passage en AUTOPILOT"
                )
            else:
                info["why"] = (
                    f"Somnolence suspectée : yeux fermés {eyes_closed_sec:.1f}s / "
                    f"{self.confirm_closed_s:.0f}s — attente confirmation"
                )

        # ------ 3) DROWSINESS_CONFIRMED_ALERT ------
        elif self.state == "DROWSINESS_CONFIRMED_ALERT":
            info["timeline"]["confirmed_alert"] = True
            if recovered:
                self.reset()
                info["why"] = "Conducteur réveillé avant prise de contrôle — retour MANUEL"
            else:
                elapsed = self._now() - (self.alert_start_t or self._now())
                remain  = max(0.0, self.alert_seconds - elapsed)
                info["countdown_s"] = remain
                if remain <= 0.0:
                    self.state = "KEEP_LANE_SLOWDOWN"
                    info["why"] = (
                        "Alerte terminée — prise de contrôle automatique ADAS. "
                        f"Voie actuelle : {current_lane}/{total_lanes}"
                    )
                else:
                    info["why"] = (
                        f"Alerte conducteur en cours — prise de contrôle dans {remain:.1f}s. "
                        "Réveillez-vous ou appuyez sur M."
                    )

        # ------ 4) KEEP_LANE_SLOWDOWN ------
        elif self.state == "KEEP_LANE_SLOWDOWN":
            info["timeline"]["keep_lane_slowdown"] = True
            if recovered:
                self.reset()
                info["why"] = "Conducteur réveillé — retour au mode MANUEL"
            else:
                if rightmost_reached_effective:
                    # Already on rightmost lane → go straight to braking
                    self.state = "GRADUAL_BRAKE"
                    info["why"] = (
                        f"Déjà sur la voie la plus à droite (voie {current_lane}/{total_lanes}) : "
                        "freinage progressif immédiat"
                    )
                else:
                    # Right lane potential exists → go check it
                    self.state = "CHECK_RIGHT_LANE"
                    info["why"] = (
                        f"Voie {current_lane}/{total_lanes} — "
                        "vérification de la sécurité de la voie à droite"
                    )

        # ------ 5) CHECK_RIGHT_LANE ------
        elif self.state == "CHECK_RIGHT_LANE":
            info["timeline"]["check_right_lane"] = True

            if rightmost_reached_effective or not right_lane_exists:
                # We are already on rightmost lane (or single-lane road)
                self.state = "GRADUAL_BRAKE"
                info["why"] = (
                    f"Voie la plus à droite atteinte (voie {current_lane}/{total_lanes}) : "
                    "déclenchement du freinage progressif"
                )

            elif lane_change_allowed:
                # All safety conditions satisfied → execute one lane change
                self.state = "CHANGE_ONE_LANE_RIGHT"
                info["why"] = (
                    f"Voie droite libre et sécurisée depuis voie {current_lane} → "
                    f"voie {max(1, current_lane - 1)} : changement autorisé"
                )

            else:
                # Conditions not met → keep lane + increment failure counter
                self.right_check_fail_count += 1
                info["right_check_fail_count"] = self.right_check_fail_count

                # Build detailed reason string
                reasons = []
                if not right_lane_exists:
                    reasons.append("aucune voie à droite disponible")
                if not right_lane_detected:
                    reasons.append("voie droite non détectée par la perception")
                if not right_lane_free:
                    reasons.append("voie droite occupée par un autre véhicule")
                if obstacle_detected:
                    reasons.append("obstacle détecté à droite")
                if not perception_ok:
                    reasons.append(f"confiance perception insuffisante ({perception_confidence:.0%})")
                if not vehicle_stable:
                    reasons.append("véhicule non stable")
                if not dist_ok:
                    reasons.append(f"distance sécurité < {self.min_stop_distance_m:.1f} m")
                reason_str = ", ".join(reasons) if reasons else "conditions non satisfaites"

                # Check if fallback should be triggered
                fallback_now = (
                    fallback_allowed
                    and (
                        self.right_check_fail_count >= int(max_right_checks)
                        or bool(emergency_stop_required)
                        or not perception_ok
                    )
                )
                info["fallback_stop_triggered"] = bool(fallback_now)

                if fallback_now:
                    self.state = "GRADUAL_BRAKE"
                    info["why"] = (
                        f"Fallback déclenché après {self.right_check_fail_count} essai(s) "
                        f"({reason_str}) — arrêt contrôlé dans la voie {current_lane} "
                        "en dernier recours"
                    )
                else:
                    self.state = "KEEP_LANE_SLOWDOWN"
                    remaining = max(0, int(max_right_checks) - self.right_check_fail_count)
                    info["why"] = (
                        f"Voie droite non sûre ({reason_str}) — "
                        f"tentative {self.right_check_fail_count}/{max_right_checks} "
                        f"({remaining} essai(s) restant) : maintien voie, re-vérification"
                    )

        # ------ 6) CHANGE_ONE_LANE_RIGHT ------
        elif self.state == "CHANGE_ONE_LANE_RIGHT":
            info["timeline"]["change_right"]      = True
            info["lane_change_in_progress"]       = True

            if lane_change_done:
                # Successful lane change
                self.right_check_fail_count       = 0
                info["right_check_fail_count"]    = 0

                if rightmost_reached_effective:
                    self.state = "GRADUAL_BRAKE"
                    info["why"] = (
                        f"Changement de voie terminé — voie la plus à droite atteinte "
                        f"(voie {current_lane}/{total_lanes}) : freinage progressif"
                    )
                else:
                    self.state = "REPEAT_TO_RIGHTMOST"
                    info["why"] = (
                        f"Changement de voie terminé (maintenant voie {current_lane}/{total_lanes}) : "
                        "encore des voies à atteindre — poursuite vers la droite"
                    )
            else:
                next_lane = max(1, current_lane - 1)
                info["lane_change_in_progress"] = True
                info["why"] = (
                    f"Changement d'une voie à droite en cours : "
                    f"voie {current_lane} → voie {next_lane} "
                    f"(total : {total_lanes} voies)"
                )

        # ------ 7) REPEAT_TO_RIGHTMOST ------
        elif self.state == "REPEAT_TO_RIGHTMOST":
            info["timeline"]["repeat_to_rightmost"] = True

            if rightmost_reached_effective or not right_lane_exists:
                self.state = "GRADUAL_BRAKE"
                info["why"] = (
                    f"Voie la plus à droite atteinte (voie {current_lane}/{total_lanes}) : "
                    "déclenchement du freinage progressif"
                )
            else:
                # More lanes remain to the right → loop back to check
                self.state = "CHECK_RIGHT_LANE"
                info["why"] = (
                    f"Maintenant en voie {current_lane}/{total_lanes} — "
                    f"encore {current_lane - 1} voie(s) à droite : nouvelle vérification"
                )

        # ------ 8) GRADUAL_BRAKE ------
        elif self.state == "GRADUAL_BRAKE":
            info["timeline"]["gradual_brake"]  = True
            info["braking_in_progress"]        = True

            if stopped or float(ego_speed_kmh) <= 0.5:
                self.state = "STOPPED_HAZARD"
                info["why"] = "Arrêt complet atteint — feux de détresse actifs"
            else:
                info["why"] = (
                    f"Freinage progressif en cours : {ego_speed_kmh:.1f} km/h → 0 "
                    f"(voie {current_lane}/{total_lanes})"
                )

        # ------ 9) STOPPED_HAZARD ------
        elif self.state == "STOPPED_HAZARD":
            info["timeline"]["stopped_hazard"] = True
            info["braking_in_progress"]        = False

            if recovered:
                self.reset()
                info["why"] = "Conducteur réveillé — retour au mode MANUEL"
            else:
                info["why"] = (
                    f"Véhicule arrêté en sécurité — voie {current_lane}/{total_lanes}. "
                    "Feux de détresse actifs. En attente conducteur ou opérateur."
                )

        # ------------------------------------------------------------------ #
        # POST-PROCESSING: timeline, mode, bridge action
        # ------------------------------------------------------------------ #

        state_to_key = {
            "NORMAL":                    "normal",
            "DROWSINESS_SUSPECTED":      "suspected",
            "DROWSINESS_CONFIRMED_ALERT": "confirmed_alert",
            "KEEP_LANE_SLOWDOWN":        "keep_lane_slowdown",
            "CHECK_RIGHT_LANE":          "check_right_lane",
            "CHANGE_ONE_LANE_RIGHT":     "change_right",
            "REPEAT_TO_RIGHTMOST":       "repeat_to_rightmost",
            "GRADUAL_BRAKE":             "gradual_brake",
            "STOPPED_HAZARD":            "stopped_hazard",
        }
        info["timeline"][state_to_key[self.state]] = True

        # --- Control mode update ---
        # AUTOPILOT: whenever the system is in a safety state or has confirmed drowsiness.
        # MANUAL:    only in NORMAL or DROWSINESS_SUSPECTED.
        if self.state in self.SAFETY_STATES or self.state == "DROWSINESS_CONFIRMED_ALERT":
            self.control_mode = "AUTOPILOT"
        elif self.state in ("NORMAL", "DROWSINESS_SUSPECTED"):
            self.control_mode = "MANUAL"

        info["control_mode"]         = self.control_mode
        info["autopilot_requested"]  = (self.control_mode == "AUTOPILOT")
        info["safety_process_active"] = (self.state in self.SAFETY_STATES)
        info["lane_change_in_progress"] = (self.state == "CHANGE_ONE_LANE_RIGHT")
        info["braking_in_progress"]     = (self.state == "GRADUAL_BRAKE")

        # Fallback why message if still empty
        if not info.get("why"):
            if self.control_mode == "AUTOPILOT":
                info["why"] = f"Mode AUTOPILOT actif — état {self.state}"
            else:
                info["why"] = "Mode MANUEL : conducteur en contrôle"

        # --- Bridge action ---
        if self.state in self.SAFETY_STATES:
            info["security_mode_requested"] = True
            info["bridge_action"]           = "BRAKE"
            self.last_bridge_action         = "BRAKE"
        elif self.state == "DROWSINESS_CONFIRMED_ALERT":
            info["security_mode_requested"] = True
            info["bridge_action"]           = "BRAKE"
            self.last_bridge_action         = "BRAKE"
        elif self.state == "NORMAL":
            info["bridge_action"]           = "MANUAL_MODE"
            self.last_bridge_action         = "MANUAL_MODE"

        return self.state, info
