#!/usr/bin/env python3
"""SO101 Arm Bridge — CLI entrypoint for Octos skill.

Usage: python3 so101_bridge.py <tool_name>
  stdin: JSON params
  stdout: {"output": "...", "success": true/false}
"""

import sys, json, os, glob, subprocess, signal

BRIDGE_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(BRIDGE_DIR)
sys.path.insert(0, BRIDGE_DIR)

from motors.feetech.feetech import FeetechMotorsBus, OperatingMode
from motors.motors_bus import Motor, MotorNormMode, MotorCalibration

VISION_DIR = os.path.join(SKILL_DIR, "vision")
sys.path.insert(0, VISION_DIR)
from camera import Camera
from block_detector import detect_blocks

SERIAL_GLOB = "/dev/tty.usbmodem*"
CALIB_DIR = os.path.join(BRIDGE_DIR, "calibration")

MOTORS_DEF = {
    "shoulder_pan":  Motor(1, "sts3215", MotorNormMode.DEGREES),
    "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
    "elbow_flex":    Motor(3, "sts3215", MotorNormMode.DEGREES),
    "wrist_flex":    Motor(4, "sts3215", MotorNormMode.DEGREES),
    "wrist_roll":    Motor(5, "sts3215", MotorNormMode.DEGREES),
    "gripper":       Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
}

HOME_POSITION = {
    "shoulder_pan": -3.60, "shoulder_lift": -1.93, "elbow_flex": 7.52,
    "wrist_flex": 81.05, "wrist_roll": -2.86, "gripper": 10,
}


def find_port():
    ports = sorted(glob.glob(SERIAL_GLOB))
    return ports[0] if ports else None


def load_calibration(role="follower"):
    path = os.path.join(CALIB_DIR, f"SO101-{role}.json")
    with open(path) as f:
        raw = json.load(f)
    return {
        name: MotorCalibration(
            id=cfg["id"], drive_mode=cfg["drive_mode"],
            homing_offset=cfg["homing_offset"],
            range_min=cfg["range_min"], range_max=cfg["range_max"],
        )
        for name, cfg in raw.items()
    }


def make_bus():
    port = find_port()
    if port is None:
        fail(f"No serial port matching {SERIAL_GLOB}")
    calib = load_calibration("follower")
    return FeetechMotorsBus(port=port, motors=MOTORS_DEF, calibration=calib)


def ok(msg):
    print(json.dumps({"output": msg, "success": True}))
    sys.exit(0)


def fail(msg):
    print(json.dumps({"output": msg, "success": False}))
    sys.exit(1)


def _enable_torque_and_mode(bus):
    """Sync Goal_Position to current position, then enable torque & mode.

    Syncing first prevents the arm from jumping to old Goal_Position values
    when torque is re-enabled after manual positioning (estop).
    Also sets a safe low movement speed to prevent sudden fast motions.
    """
    import time
    current = bus.sync_read("Present_Position")
    for name in bus.motors:
        bus.write("Goal_Position", name, current[name])
        time.sleep(0.01)
    for motor in bus.motors:
        try:
            bus.write("Torque_Enable", motor, 1)
        except Exception:
            pass
        try:
            bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        except Exception:
            pass
        try:
            bus.write("Goal_Velocity", motor, 500)  # 50 RPM
        except Exception:
            pass
        except Exception:
            pass


def handle_read_joints(_params):
    bus = make_bus()
    bus.connect()
    positions = bus.sync_read("Present_Position")
    bus.disconnect(disable_torque=False)
    result = {name: round(val, 2) for name, val in positions.items()}
    ok(json.dumps({"joints": result}))


def handle_move_to(params):
    target = params.get("joints", {})
    if not target:
        fail('Missing "joints". Example: {"joints": {"shoulder_pan": 0.0}}')

    bus = make_bus()
    bus.connect()
    _enable_torque_and_mode(bus)

    current = bus.sync_read("Present_Position")
    goal_pos = {}
    for name, motor in bus.motors.items():
        goal_pos[name] = target.get(name, current.get(name, 0))

    # Validate against joint limits
    from kinematics import JOINT_LIMITS_DEG
    limit_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    for i, name in enumerate(limit_names):
        lo, hi = JOINT_LIMITS_DEG[i]
        val = goal_pos.get(name, 0)
        if val < lo or val > hi:
            bus.disconnect(disable_torque=True)
            fail(f"JOINT LIMIT VIOLATION: {name}={val:.1f}° (allowed: [{lo:.0f}°, {hi:.0f}°]). Command REJECTED.")

    # Use sequential bus.write() (writeTxRx) instead of sync_write (syncWriteTxOnly)
    # because sync_write is unreliable for multi-joint moves — servos don't reach targets
    import time
    for name in bus.motors:
        bus.write("Goal_Position", name, goal_pos[name])
        time.sleep(0.02)  # small delay between writes for servo processing

    bus.disconnect(disable_torque=False)
    ok(f"Moved to: {json.dumps({k: round(v,2) for k,v in goal_pos.items()})}")


def handle_gripper(params):
    action = params.get("action", "")
    if action not in ("open", "close"):
        fail('action must be "open" or "close"')

    # Only connect gripper motor to avoid failure when other motors are offline
    port = find_port()
    if port is None:
        fail(f"No serial port matching {SERIAL_GLOB}")
    calib = load_calibration("follower")
    gripper_bus = FeetechMotorsBus(
        port=port,
        motors={"gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100)},
        calibration={"gripper": calib["gripper"]},
    )
    gripper_bus.connect()

    import time
    try:
        gripper_bus.write("Torque_Enable", "gripper", 1)
    except Exception:
        pass
    try:
        gripper_bus.write("Operating_Mode", "gripper", OperatingMode.POSITION.value)
    except Exception:
        pass
    try:
        gripper_bus.write("Goal_Velocity", "gripper", 800)
    except Exception:
        pass

    target = 70 if action == "open" else 10
    for _ in range(2):
        gripper_bus.write("Goal_Position", "gripper", target)
    time.sleep(1)

    gripper_bus.disconnect(disable_torque=False)
    ok(f"Gripper {action}")


def handle_move_home(_params):
    handle_move_to({"joints": HOME_POSITION})


def handle_estop(_params):
    bus = make_bus()
    bus.connect()
    bus.disable_torque()
    bus.disconnect(disable_torque=True)
    ok("Emergency stop: torque disabled on all motors")


def handle_capture_frame(_params):
    cam = Camera()
    try:
        jpeg_b64 = cam.read_jpeg_base64()
        ok(json.dumps({"image_base64": jpeg_b64}))
    finally:
        cam.close()


def handle_detect_blocks(params):
    target_colors = params.get("colors", None)
    cam = Camera()
    try:
        frame = cam.read()
        blocks = detect_blocks(frame, target_colors)
        ok(json.dumps({"blocks": blocks, "count": len(blocks)}))
    finally:
        cam.close()


PID_FILE = "/tmp/so101_camera_preview.pid"
PREVIEW_SCRIPT = os.path.join(SKILL_DIR, "vision", "preview.py")


def handle_preview_camera(_params):
    """Launch camera preview as background subprocess."""
    if os.path.exists(PID_FILE):
        try:
            with open(PID_FILE) as f:
                old_pid = int(f.read().strip())
            os.kill(old_pid, 0)
            ok("Camera preview already running")
            return
        except (OSError, ValueError):
            os.remove(PID_FILE)

    # Use shell background to preserve macOS GUI access
    subprocess.Popen(
        f"{sys.executable} {PREVIEW_SCRIPT} &",
        shell=True,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    # Give the script a moment to write PID
    import time
    time.sleep(0.5)
    try:
        with open(PID_FILE) as f:
            pid = f.read().strip()
        ok(f"Camera preview started (PID: {pid})")
    except Exception:
        ok("Camera preview started")


def handle_stop_preview(_params):
    """Stop the camera preview subprocess."""
    if not os.path.exists(PID_FILE):
        ok("Camera preview not running")
        return
    try:
        with open(PID_FILE) as f:
            pid = int(f.read().strip())
        os.kill(pid, signal.SIGTERM)
        os.remove(PID_FILE)
        ok("Camera preview stopped")
    except (OSError, ValueError, ProcessLookupError) as e:
        try:
            os.remove(PID_FILE)
        except OSError:
            pass
        ok(f"Camera preview stopped (cleanup: {e})")


CALIB_FILE = os.path.join(SKILL_DIR, "calibration_points.json")


def _load_calib():
    if not os.path.exists(CALIB_FILE):
        return []
    with open(CALIB_FILE) as f:
        return json.load(f).get("points", [])


def _save_calib(points):
    with open(CALIB_FILE, "w") as f:
        json.dump({"points": points}, f, indent=2)


def handle_calibrate_point(params):
    """Record a calibration point: current block pixel + current arm joints."""
    color = params.get("color", None)

    cam = Camera()
    try:
        frame = cam.read()
        blocks = detect_blocks(frame, [color] if color else None)
    finally:
        cam.close()

    if not blocks:
        fail(f"No {'block of color ' + color if color else 'blocks'} detected. Place a block in view first.")

    # Use the largest block
    block = max(blocks, key=lambda b: b["width"] * b["height"])

    bus = make_bus()
    bus.connect()
    joints = bus.sync_read("Present_Position")
    bus.disconnect(disable_torque=False)

    point = {
        "pixel": {"cx": block["cx"], "cy": block["cy"], "color": block["color"]},
        "joints": {k: round(v, 2) for k, v in joints.items()},
    }

    points = _load_calib()
    points.append(point)
    _save_calib(points)

    ok(json.dumps({"recorded": point, "total_points": len(points)}))


def _move_joints(bus, targets):
    """Write Goal_Position to multiple motors sequentially using writeTxRx."""
    import time
    for name in bus.motors:
        if name in targets:
            # Set movement speed before each move (500 = 50 RPM)
            try:
                bus.write("Goal_Velocity", name, 500)
            except Exception:
                pass
            for attempt in range(3):
                try:
                    bus.write("Goal_Position", name, targets[name])
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(0.1)
            time.sleep(0.08)  # delay between motors to avoid bus congestion


HAND_EYE_FILE = os.path.join(CALIB_DIR, "hand_eye.json")


def _load_hand_eye():
    """Load hand-eye calibration: camera extrinsics and table height."""
    if not os.path.exists(HAND_EYE_FILE):
        return None
    with open(HAND_EYE_FILE) as f:
        return json.load(f)


def handle_grasp_block(params):
    """Autonomous grasp using hand-eye calibration.

    Pipeline: detect pixel → compute block world (X,Y,Z=-15cm fixed) → IK → grasp.
    Requires hand-eye calibration (at least 6 calibration poses).
    """
    import time
    import numpy as np

    color = params.get("color", "yellow")

    # Load hand-eye calibration
    calib = _load_hand_eye()
    if calib is None:
        fail("No hand-eye calibration. Run calibrate_point at 6+ poses with block fixed, then run calibration solver.")

    T_cam_rpy = calib["T_cam_in_wrist"]["rpy"]
    T_cam_trans = calib["T_cam_in_wrist"]["translation"]
    fx, fy = calib["camera"]["fx"], calib["camera"]["fy"]
    cx0, cy0 = calib["camera"]["cx"], calib["camera"]["cy"]
    Z_BLOCK = -0.125  # fixed block Z in base frame (meters)

    # Build T_cam_in_wrist matrix
    from kinematics import forward_kinematics, inverse_kinematics, _rpy_to_rot
    R_cam = _rpy_to_rot(T_cam_rpy)
    T_cam_in_wrist = np.eye(4)
    T_cam_in_wrist[:3, :3] = R_cam
    T_cam_in_wrist[:3, 3] = T_cam_trans

    bus = make_bus()
    bus.connect()
    _enable_torque_and_mode(bus)

    # 1. Move to home, open gripper
    _move_joints(bus, HOME_POSITION)
    time.sleep(2.0)
    bus.write("Goal_Position", "gripper", 70)
    time.sleep(1.0)

    # 2. Detect block from home position
    cam = Camera()
    frame = cam.read()
    blocks = detect_blocks(frame, [color])

    if not blocks:
        cam.close()
        bus.disconnect(disable_torque=False)
        fail(f"No {color} block detected from search position")

    block = max(blocks, key=lambda b: b["width"] * b["height"])
    cx, cy = block["cx"], block["cy"]

    # 3. Compute block world position from pixel
    # Get current wrist pose via FK
    cur_joints = bus.sync_read("Present_Position")
    j5 = [cur_joints[k] for k in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]]
    fk = forward_kinematics(j5, with_gripper=False)
    T_base_to_wrist = fk["transform"]

    # Camera pose in base frame
    T_base_to_cam = T_base_to_wrist @ T_cam_in_wrist

    # Ray direction in camera frame
    dx = (cx - cx0) / fx
    dy = (cy - cy0) / fy

    # Intersect ray with plane Z = Z_BLOCK in base frame
    a = T_base_to_cam[2, 0] * dx + T_base_to_cam[2, 1] * dy + T_base_to_cam[2, 2]
    b = Z_BLOCK - T_base_to_cam[2, 3]

    if abs(a) < 1e-6:
        bus.disconnect(disable_torque=False)
        fail("Camera ray parallel to table plane — cannot compute block position")

    lam = b / a
    if lam <= 0:
        bus.disconnect(disable_torque=False)
        fail(f"Block behind camera (λ={lam:.2f}) — check calibration")

    # Block world position — split left/right due to table tilt
    if cx > cx0:
        # Right side: different Z plane, X/Y offsets
        Z_BLOCK_R = -0.145
        b_r = Z_BLOCK_R - T_base_to_cam[2, 3]
        lam_r = b_r / a
        if lam_r <= 0:
            bus.disconnect(disable_torque=False)
            fail(f"Block behind camera (right, λ={lam_r:.2f})")
        P_cam = np.array([lam_r * dx, lam_r * dy, lam_r, 1.0])
        P_base = T_base_to_cam @ P_cam
        X_block = P_base[0] - 0.005  # X - 0.5cm (right)
        Y_block = P_base[1] + 0.085  # Y + 8.5cm (right)
        Z_eff = Z_BLOCK_R
    else:
        # Left side: original calibration
        P_cam = np.array([lam * dx, lam * dy, lam, 1.0])
        P_base = T_base_to_cam @ P_cam
        X_block = P_base[0] - 0.025  # X - 2.5cm (left)
        Y_block = P_base[1] + 0.015  # Y + 1.5cm (left)
        Z_eff = Z_BLOCK

    # 4. IK: compute joint angles to reach block
    target_xyz = (X_block, Y_block, Z_eff + 0.02)

    ik_result = inverse_kinematics(target_xyz, j5, max_iter=500, lr=0.5, tol=1e-4,
                                    with_gripper=True)
    if ik_result is None:
        bus.disconnect(disable_torque=False)
        fail(f"IK failed for target {target_xyz}")

    # 5. Move to block position
    _move_joints(bus, {"shoulder_pan": ik_result[0], "shoulder_lift": ik_result[1],
                        "elbow_flex": ik_result[2], "wrist_flex": ik_result[3],
                        "wrist_roll": ik_result[4]})
    time.sleep(4.0)

    # Close gripper to 10 (not 0) to avoid stall when holding block
    bus.write("Goal_Position", "gripper", 10)
    time.sleep(5.0)

    # Lift 7cm above grasp position before returning home
    lift_xyz = (X_block, Y_block, Z_eff + 0.07)
    lift_ik = inverse_kinematics(lift_xyz, ik_result, max_iter=500, lr=0.5, tol=1e-4,
                                  with_gripper=True)
    if lift_ik is not None:
        _move_joints(bus, {"shoulder_pan": lift_ik[0], "shoulder_lift": lift_ik[1],
                            "elbow_flex": lift_ik[2], "wrist_flex": lift_ik[3],
                            "wrist_roll": lift_ik[4]})
        time.sleep(2.0)

    # Return home (gripper stays closed)
    _move_joints(bus, HOME_POSITION)
    time.sleep(4.0)

    # 6. Detect black box and drop block
    drop_frame = cam.read()
    drop_blocks = detect_blocks(drop_frame, ["black"])
    cam.close()

    if drop_blocks:
        # Use largest black contour as drop target
        black_box = max(drop_blocks, key=lambda b: b["width"] * b["height"])
        bx, by = black_box["cx"], black_box["cy"]

        # Compute world position with Z=-5cm
        cur_j = bus.sync_read("Present_Position")
        j5_drop = [cur_j[k] for k in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]]
        fk_drop = forward_kinematics(j5_drop, with_gripper=False)
        T_base_to_cam_drop = fk_drop["transform"] @ T_cam_in_wrist

        dx_d = (bx - cx0) / fx
        dy_d = (by - cy0) / fy
        Z_DROP = -0.02
        a_d = T_base_to_cam_drop[2, 0] * dx_d + T_base_to_cam_drop[2, 1] * dy_d + T_base_to_cam_drop[2, 2]
        b_d = Z_DROP - T_base_to_cam_drop[2, 3]
        lam_d = b_d / a_d
        P_drop = T_base_to_cam_drop @ np.array([lam_d * dx_d, lam_d * dy_d, lam_d, 1.0])

        # IK to drop position
        drop_target = (P_drop[0], P_drop[1], Z_DROP)
        drop_ik = inverse_kinematics(drop_target, j5_drop, max_iter=500, lr=0.5, tol=1e-4,
                                     with_gripper=True)
        if drop_ik is not None:
            _move_joints(bus, {"shoulder_pan": drop_ik[0], "shoulder_lift": drop_ik[1],
                                "elbow_flex": drop_ik[2], "wrist_flex": drop_ik[3],
                                "wrist_roll": drop_ik[4]})
            time.sleep(3.0)

            # Open gripper to release
            bus.write("Goal_Position", "gripper", 70)
            time.sleep(2.0)

            # Return home
            _move_joints(bus, HOME_POSITION)
            time.sleep(4.0)

    cam.close()

    bus.disconnect(disable_torque=False)
    ok(json.dumps({"grasped": True, "color": color, "method": "hand_eye_ik",
                    "block_world": [round(X_block, 4), round(Y_block, 4), round(Z_eff, 4)],
                    "target_joints": [round(a, 2) for a in ik_result],
                    "dropped": drop_blocks is not None and len(drop_blocks) > 0}))


# ---- Camera + Hand-Eye Calibration Tools ----

from calibration.calib_tools import (
    capture_chessboard_image, calibrate_camera_intrinsics,
    collect_hand_eye_pose, solve_hand_eye,
    INTRINSICS_FILE, HAND_EYE_DATA as _HAND_EYE_DATA_PATH,
)

CHESSBOARD_SQUARE_MM = 20  # default — user measures printed square


def handle_capture_chessboard(params):
    """Capture frame, detect 9x6 chessboard, save image for intrinsics calibration."""
    sq_mm = params.get("square_size_mm", CHESSBOARD_SQUARE_MM)
    cam = Camera()
    try:
        frame = cam.read()
        result = capture_chessboard_image(frame, sq_mm)
    finally:
        cam.close()

    if result is None:
        fail("No chessboard detected. Make sure the 9x6 chessboard is fully visible with good lighting.")
    ok(json.dumps(result))


def handle_calibrate_camera(params):
    """Run camera intrinsics calibration on saved chessboard images."""
    sq_mm = params.get("square_size_mm", CHESSBOARD_SQUARE_MM)
    try:
        result = calibrate_camera_intrinsics(sq_mm)
    except (FileNotFoundError, ValueError) as e:
        fail(str(e))

    fx = result["camera_matrix"][0][0]
    fy = result["camera_matrix"][1][1]
    cx = result["camera_matrix"][0][2]
    cy = result["camera_matrix"][1][2]
    err = result["reprojection_error_px"]

    ok(json.dumps({
        "message": f"Camera calibrated: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}, reproj_err={err:.3f}px",
        "intrinsics": result,
    }))


def handle_hand_eye_collect(params):
    """Record one hand-eye calibration pose.

    Chessboard must be fixed on the table. Arm is at current position.
    Saves T_base_to_wrist (from FK) + T_target2cam (from solvePnP).
    """
    sq_mm = params.get("square_size_mm", CHESSBOARD_SQUARE_MM)

    # Read joints
    bus = make_bus()
    bus.connect()
    joints = bus.sync_read("Present_Position")
    bus.disconnect(disable_torque=False)

    # Capture frame and detect chessboard
    cam = Camera()
    try:
        frame = cam.read()
        result = collect_hand_eye_pose(frame, joints, sq_mm)
    finally:
        cam.close()

    if result is None:
        fail("No chessboard detected. Chessboard must be fixed on table and visible from current arm pose.")

    ok(json.dumps({
        "message": f"Hand-eye pose {result['pose_index'] + 1}/{result['total_poses']} recorded. Total: {result['total_poses']}",
        **result,
        "joints": {k: round(v, 2) for k, v in joints.items()},
    }))


def handle_hand_eye_solve(params):
    """Solve AX=XB hand-eye calibration using OpenCV calibrateHandEye.

    Requires at least 6 hand_eye_collect poses.
    Saves hand_eye.json with T_cam_in_wrist, camera intrinsics, and Z_table.
    """
    method = params.get("method", "tsai")
    try:
        result, verification = solve_hand_eye(method)
    except (FileNotFoundError, ValueError) as e:
        fail(str(e))

    ok(json.dumps({
        "message": (
            f"Hand-eye solved ({method}, {result['num_poses']} poses). "
            f"Z_table={result['Z_table']:.4f}m. "
            f"Target consistency: max_dev={verification['max_deviation_mm']:.1f}mm"
        ),
        "calibration": result,
        "verification": verification,
    }))


TOOLS = {
    "read_joints": handle_read_joints,
    "move_to": handle_move_to,
    "gripper": handle_gripper,
    "move_home": handle_move_home,
    "estop": handle_estop,
    "capture_frame": handle_capture_frame,
    "detect_blocks": handle_detect_blocks,
    "preview_camera": handle_preview_camera,
    "stop_preview": handle_stop_preview,
    "calibrate_point": handle_calibrate_point,
    "grasp_block": handle_grasp_block,
    "capture_chessboard": handle_capture_chessboard,
    "calibrate_camera": handle_calibrate_camera,
    "hand_eye_collect": handle_hand_eye_collect,
    "hand_eye_solve": handle_hand_eye_solve,
}


def main():
    tool_name = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    stdin_raw = sys.stdin.read().strip()
    params = json.loads(stdin_raw) if stdin_raw else {}

    handler = TOOLS.get(tool_name)
    if handler is None:
        fail(f"Unknown tool '{tool_name}'. Available: {list(TOOLS.keys())}")
    handler(params)


if __name__ == "__main__":
    main()
