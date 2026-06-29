#!/usr/bin/env python3
"""Move to home, capture chessboard, check hand-eye projection error."""
import sys, os, json, time
import numpy as np
import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BRIDGE_DIR = os.path.dirname(SCRIPT_DIR)
SKILL_DIR = os.path.dirname(BRIDGE_DIR)
sys.path.insert(0, BRIDGE_DIR)
sys.path.insert(0, os.path.join(SKILL_DIR, "vision"))

from kinematics import forward_kinematics

HOME = {"shoulder_pan": -3.60, "shoulder_lift": -1.93, "elbow_flex": 7.52,
        "wrist_flex": 81.05, "wrist_roll": -2.86, "gripper": 3.78}

# Load hand-eye
with open(os.path.join(SCRIPT_DIR, "hand_eye.json")) as f:
    he = json.load(f)
with open(os.path.join(SCRIPT_DIR, "camera_intrinsics.json")) as f:
    Kdata = json.load(f)

K = np.array(Kdata["camera_matrix"])
dist = np.array(Kdata["distortion_coefficients"]) if "distortion_coefficients" in Kdata else np.zeros(5)
Z_table = he["Z_table"]
t_cam_in_wrist = np.array(he["T_cam_in_wrist"]["translation"])
rpy_cam = he["T_cam_in_wrist"]["rpy"]

from scipy.spatial.transform import Rotation
R_cam_in_wrist = Rotation.from_euler('xyz', rpy_cam).as_matrix()
T_cam_in_wrist = np.eye(4)
T_cam_in_wrist[:3,:3] = R_cam_in_wrist
T_cam_in_wrist[:3,3] = t_cam_in_wrist

print(f"Z_table = {Z_table:.4f}m")
print(f"T_cam_in_wrist:\n{T_cam_in_wrist}")

# Connect arm
from motors.feetech.feetech import FeetechMotorsBus, OperatingMode
from motors.motors_bus import Motor, MotorNormMode, MotorCalibration
import glob

MOTORS_DEF = {
    "shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
    "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
    "elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES),
    "wrist_flex": Motor(4, "sts3215", MotorNormMode.DEGREES),
    "wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES),
    "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
}

port = sorted(glob.glob("/dev/tty.usbmodem*"))[0]
with open(os.path.join(BRIDGE_DIR, "calibration", "SO101-follower.json")) as f:
    raw = json.load(f)
calib = {name: MotorCalibration(id=cfg["id"], drive_mode=cfg["drive_mode"],
         homing_offset=cfg["homing_offset"], range_min=cfg["range_min"],
         range_max=cfg["range_max"]) for name, cfg in raw.items()}

bus = FeetechMotorsBus(port=port, motors=MOTORS_DEF, calibration=calib)
bus.connect()

# Enable torque
current = bus.sync_read("Present_Position")
for name in bus.motors:
    bus.write("Goal_Position", name, current[name])
    time.sleep(0.01)
for motor in bus.motors:
    try:
        bus.write("Torque_Enable", motor, 1)
    except: pass
    try:
        bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
    except: pass
    try:
        bus.write("Goal_Velocity", motor, 100)
    except: pass

# Move to home
print("Moving to home...")
for name in bus.motors:
    bus.write("Goal_Position", name, HOME[name])
    time.sleep(0.02)

time.sleep(3)

# Read actual positions
actual = bus.sync_read("Present_Position")
bus.disconnect(disable_torque=False)
print(f"Actual joints: {json.dumps({k:round(v,2) for k,v in actual.items()})}")

# FK at home
j5 = [actual["shoulder_pan"], actual["shoulder_lift"], actual["elbow_flex"],
      actual["wrist_flex"], actual["wrist_roll"]]
fk = forward_kinematics(j5, with_gripper=False)
T_wrist_in_base = fk["transform"]
print(f"Wrist position: {fk['position']}")

T_cam_in_base = T_wrist_in_base @ T_cam_in_wrist
R_cam_in_base = T_cam_in_base[:3,:3]
t_cam_in_base = T_cam_in_base[:3,3]
print(f"Camera in base: {t_cam_in_base}")

# Capture image
from camera import Camera
cam = Camera()
frame = cam.read()

# Detect chessboard
SQUARE_MM = 25
pattern = (10, 7)
success, corners = cv2.findChessboardCorners(frame, pattern,
    cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK)
if not success:
    # Try (9,6)
    pattern = (9, 6)
    success, corners = cv2.findChessboardCorners(frame, pattern,
        cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK)

if not success:
    print("ERROR: Could not detect chessboard!")
    cam.release()
    sys.exit(1)

print(f"Chessboard detected: {len(corners)} corners, pattern={pattern}")

# Refine corners
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
corners = cv2.cornerSubPix(gray, corners, (5,5), (-1,-1),
    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))

# Build object points (Z=0 on chessboard)
objp = np.zeros((pattern[0]*pattern[1], 3), np.float32)
objp[:,:2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1,2) * SQUARE_MM * 0.001

# Solve PnP
success, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
R_cb_in_cam = cv2.Rodrigues(rvec)[0]
t_cb_in_cam = tvec.flatten()

# Chessboard in base frame
t_cb_in_base = t_cam_in_base + R_cam_in_base @ t_cb_in_cam

print(f"\nChessboard origin in base frame: X={t_cb_in_base[0]:.4f}, Y={t_cb_in_base[1]:.4f}, Z={t_cb_in_base[2]:.4f}")
print(f"Z_table (from calibration): {Z_table:.4f}")
print(f"Z error: {t_cb_in_base[2] - Z_table:.4f}m = {(t_cb_in_base[2]-Z_table)*1000:.1f}mm")

# Also project all 4 corners to base frame
# First and last corners in top row, first and last in bottom row
corner_indices = [0, pattern[0]-1, -pattern[0], -1]
print("\nCorner world positions:")
for idx in corner_indices:
    pt_cam = np.array([objp[idx][0], objp[idx][1], 0.0])
    pt_base = t_cb_in_base + R_cam_in_base @ R_cb_in_cam @ pt_cam
    print(f"  Corner {idx}: X={pt_base[0]:.4f} Y={pt_base[1]:.4f} Z={pt_base[2]:.4f}")

# Compute chessboard corners world coords to check planarity
all_corners_base = []
for i in range(len(objp)):
    pt = t_cb_in_base + R_cam_in_base @ R_cb_in_cam @ objp[i]
    all_corners_base.append(pt)
all_corners_base = np.array(all_corners_base)
z_std = np.std(all_corners_base[:,2])
print(f"\nChessboard Z std: {z_std*1000:.2f}mm")
print(f"Chessboard Z range: [{all_corners_base[:,2].min():.4f}, {all_corners_base[:,2].max():.4f}]")

# Reprojection error
proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
reproj_err = np.mean(np.linalg.norm(corners - proj, axis=2))
print(f"\nPnP reprojection error: {reproj_err:.3f}px")

# Show image with corners
cv2.drawChessboardCorners(frame, pattern, corners, success)
cv2.imwrite(os.path.join(SCRIPT_DIR, "home_chessboard.jpg"), frame)
print(f"\nSaved annotated image to home_chessboard.jpg")
cam.release()
