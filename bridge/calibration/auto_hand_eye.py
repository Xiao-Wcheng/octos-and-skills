#!/usr/bin/env python3
"""Autonomous hand-eye data collection.

Moves arm through N poses while chessboard is FIXED on the table.
At each pose: records joint angles (→ FK → T_base_to_wrist) and
detects chessboard (→ solvePnP → T_target2cam).

After collection, solves AX=XB using OpenCV calibrateHandEye.

Usage: python3 auto_hand_eye.py [square_size_mm=20]
"""

import sys, os, json, time, glob
import numpy as np
import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BRIDGE_DIR = os.path.dirname(SCRIPT_DIR)
SKILL_DIR = os.path.dirname(BRIDGE_DIR)
sys.path.insert(0, BRIDGE_DIR)

from motors.feetech.feetech import FeetechMotorsBus, OperatingMode
from motors.motors_bus import Motor, MotorNormMode, MotorCalibration
from calib_tools import (
    detect_chessboard, collect_hand_eye_pose, solve_hand_eye,
    HAND_EYE_DATA, _load_hand_eye_data, _save_hand_eye_data,
)

SQUARE_MM = float(sys.argv[1]) if len(sys.argv) > 1 else 20
SERIAL_GLOB = "/dev/tty.usbmodem*"
CALIB_DIR = os.path.join(BRIDGE_DIR, "calibration")

MOTORS_DEF = {
    "shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
    "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
    "elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES),
    "wrist_flex": Motor(4, "sts3215", MotorNormMode.DEGREES),
    "wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES),
    "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
}

# Poses for hand-eye calibration — wider coverage for good AX=XB solution.
# shoulder_pan spans ±25°, shoulder_lift and elbow_flex vary for different
# camera heights and distances, wrist flex/roll vary orientation.
HAND_EYE_POSES = [
    # (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll)
    [-3.60, -1.93, 7.52, 81.05, -2.86],   # home
    [-20, 0, 10, 75, 0],                   # left side
    [-15, 5, 15, 70, -5],                  # left, higher
    [-10, -3, 5, 82, 3],                   # left, lower
    [-5, -1, 8, 78, 0],                    # center-left
    [0, 3, 12, 72, -3],                    # center
    [5, -2, 7, 80, 5],                     # center-right
    [10, 2, 14, 68, 0],                    # right
    [15, -4, 10, 76, -3],                   # right, lower
    [20, 1, 16, 70, 3],                    # right side
    [-18, 6, 18, 65, -5],                  # far left, high
    [-8, -6, 4, 85, 2],                    # left, very low
    [8, 4, 17, 67, 5],                     # right, higher
    [18, -3, 12, 74, -2],                  # far right
    [-25, 2, 13, 73, 0],                   # extreme left
    [25, -1, 9, 77, 0],                    # extreme right
    [0, -5, 6, 83, 0],                     # center, low
    [0, 8, 20, 62, 0],                     # center, high/extended
]


def load_calibration():
    path = os.path.join(CALIB_DIR, "SO101-follower.json")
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


def enable_torque(bus):
    current = bus.sync_read("Present_Position")
    for name in bus.motors:
        bus.write("Goal_Position", name, current[name])
        time.sleep(0.01)
    for motor in bus.motors:
        try: bus.write("Torque_Enable", motor, 1)
        except: pass
        try: bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
        except: pass
        try: bus.write("Goal_Velocity", motor, 30)
        except: pass


def move_to(bus, targets, wait=4.0):
    for name in bus.motors:
        if name in targets:
            try: bus.write("Goal_Velocity", name, 30)
            except: pass
            for attempt in range(3):
                try:
                    bus.write("Goal_Position", name, targets[name])
                    break
                except:
                    if attempt == 2:
                        raise
                    time.sleep(0.1)
            time.sleep(0.08)
    time.sleep(wait)


def main():
    port = sorted(glob.glob(SERIAL_GLOB))[0]
    calib = load_calibration()
    bus = FeetechMotorsBus(port=port, motors=MOTORS_DEF, calibration=calib)

    sys.path.insert(0, os.path.join(SKILL_DIR, "vision"))
    from camera import Camera

    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

    try:
        bus.connect()
        enable_torque(bus)
        print("Arm connected, torque enabled")
        print(f"Square size: {SQUARE_MM}mm")
        print(f"Total poses: {len(HAND_EYE_POSES)}")
        print()

        cam = Camera()
        successes = 0

        for i, angles in enumerate(HAND_EYE_POSES):
            targets = dict(zip(joint_names, angles))
            print(f"Pose {i+1}/{len(HAND_EYE_POSES)}: pan={angles[0]:.0f} lift={angles[1]:.0f} elbow={angles[2]:.0f}")

            move_to(bus, targets, wait=4.0)

            # Read actual joints
            joints = bus.sync_read("Present_Position")

            frame = cam.read()
            result = collect_hand_eye_pose(frame, joints, SQUARE_MM)

            if result:
                successes += 1
                print(f"  OK: pose {result['pose_index']}, total {result['total_poses']} collected")
            else:
                print(f"  SKIP: chessboard not detected")

        cam.close()
        bus.disconnect(disable_torque=False)

        print(f"\n=== Collected {successes}/{len(HAND_EYE_POSES)} poses ===")

        if successes >= 6:
            print("Solving hand-eye calibration (AX=XB)...")
            print()
            for method in ["tsai", "park"]:
                try:
                    result, verif = solve_hand_eye(method)
                    print(f"Method: {method}")
                    print(f"  T_cam_in_wrist RPY: {result['T_cam_in_wrist']['rpy']}")
                    print(f"  T_cam_in_wrist trans: {result['T_cam_in_wrist']['translation']}")
                    print(f"  Z_table: {result['Z_table']:.4f}m")
                    print(f"  Camera fx={result['camera']['fx']:.1f}, fy={result['camera']['fy']:.1f}")
                    print(f"  Max deviation: {verif['max_deviation_mm']:.1f}mm")
                    print()
                except Exception as e:
                    print(f"Method {method} failed: {e}")
                    print()
        else:
            print(f"ERROR: Only {successes} poses (need >=6)")

    finally:
        try:
            bus.disconnect(disable_torque=False)
        except:
            pass


if __name__ == "__main__":
    main()
