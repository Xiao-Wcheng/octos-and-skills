#!/usr/bin/env python3
"""Autonomous camera intrinsics calibration.

Moves arm through N poses, captures chessboard at each.
Designed for eye-in-hand where the chessboard is fixed on the table and
the arm moves the camera to different viewpoints.

Usage: python3 auto_calibrate_intrinsics.py [square_size_mm=20]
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
from calib_tools import detect_chessboard, capture_chessboard_image, calibrate_camera_intrinsics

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

# Home pose as reference
HOME = [-3.60, -1.93, 7.52, 81.05, -2.86]

# Poses for calibration: vary shoulder_pan, shoulder_lift, elbow_flex
# to get different camera viewpoints of the table
INTRINSICS_POSES = [
    # (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll)
    HOME,
    [-20, -5, 5, 75, -5],
    [-15, 0, 10, 70, -3],
    [-10, 5, 15, 65, 0],
    [-5, -3, 8, 80, -5],
    [0, 3, 12, 72, 0],
    [5, -1, 10, 78, 3],
    [10, 2, 15, 68, 5],
    [15, -4, 8, 82, -3],
    [20, 1, 12, 75, 0],
    [-18, 6, 18, 70, -5],
    [-8, -6, 5, 85, 3],
    [8, 4, 20, 65, 5],
    [18, -2, 14, 73, -3],
    [-12, 2, 10, 77, 0],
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


def move_to(bus, targets, wait=2.0):
    """Move joints to target positions."""
    for name in bus.motors:
        if name in targets:
            try:
                bus.write("Goal_Velocity", name, 30)
            except:
                pass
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
        print(f"Total poses planned: {len(INTRINSICS_POSES)}")
        print()

        cam = Camera()
        successes = 0
        total = 0

        for i, angles in enumerate(INTRINSICS_POSES):
            targets = dict(zip(joint_names, angles))
            print(f"Pose {i+1}/{len(INTRINSICS_POSES)}: {angles}")

            move_to(bus, targets, wait=2.5)
            total += 1

            frame = cam.read()
            result = capture_chessboard_image(frame, SQUARE_MM)

            if result:
                successes += 1
                print(f"  OK: detected {result['corners_found']} corners")
            else:
                print(f"  SKIP: no chessboard detected at this pose")

        cam.close()
        bus.disconnect(disable_torque=False)

        print(f"\n=== Collected {successes}/{total} valid images ===")

        if successes >= 5:
            print("Running camera calibration...")
            intrin = calibrate_camera_intrinsics(SQUARE_MM)
            K = intrin["camera_matrix"]
            print(f"fx={K[0][0]:.2f}, fy={K[1][1]:.2f}, cx={K[0][2]:.2f}, cy={K[1][2]:.2f}")
            print(f"Reprojection error: {intrin['reprojection_error_px']:.4f} px")
            print(f"Saved to: {os.path.join(CALIB_DIR, 'camera_intrinsics.json')}")
        else:
            print(f"ERROR: Only {successes} valid images (need >=5)")

    finally:
        try:
            bus.disconnect(disable_torque=False)
        except:
            pass


if __name__ == "__main__":
    main()
