#!/usr/bin/env python3
"""Re-run hand-eye calibration with all OpenCV methods and better diagnostics."""

import sys, os, json
import numpy as np
import cv2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BRIDGE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, BRIDGE_DIR)

from kinematics import forward_kinematics

HAND_EYE_DATA = os.path.join(SCRIPT_DIR, "hand_eye_data.json")
HAND_EYE_FILE = os.path.join(SCRIPT_DIR, "hand_eye.json")
INTRINSICS_FILE = os.path.join(SCRIPT_DIR, "camera_intrinsics.json")

with open(HAND_EYE_DATA) as f:
    data = json.load(f)
with open(INTRINSICS_FILE) as f:
    K_data = json.load(f)

print(f"Data: {len(data)} poses")
print(f"Intrinsics: fx={K_data['camera_matrix'][0][0]:.2f}, fy={K_data['camera_matrix'][1][1]:.2f}")
print()

# Prepare data
R_gripper2base, t_gripper2base = [], []
R_target2cam, t_target2cam = [], []

for pose in data:
    j5 = [pose["joints"][k] for k in
          ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]]
    fk = forward_kinematics(j5, with_gripper=False)
    T = fk["transform"]
    R_gripper2base.append(T[:3, :3])
    t_gripper2base.append(T[:3, 3].reshape(3, 1))
    R_target2cam.append(np.array(pose["R_target2cam"]))
    t_target2cam.append(np.array(pose["t_target2cam"]).reshape(3, 1))

# Try all methods
methods = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}

from scipy.spatial.transform import Rotation

results = {}
for method_name, method_val in methods.items():
    try:
        R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
            R_gripper2base, t_gripper2base,
            R_target2cam, t_target2cam,
            method=method_val,
        )
        T_cam_in_wrist = np.eye(4)
        T_cam_in_wrist[:3, :3] = R_cam2gripper
        T_cam_in_wrist[:3, 3] = t_cam2gripper.flatten()

        r = Rotation.from_matrix(R_cam2gripper)
        rpy = r.as_euler('xyz', degrees=True)

        # Verify: compute target positions
        targets = []
        for i in range(len(data)):
            T_w = np.eye(4)
            T_w[:3, :3] = R_gripper2base[i]
            T_w[:3, 3] = t_gripper2base[i].flatten()
            T_t2c = np.eye(4)
            T_t2c[:3, :3] = R_target2cam[i]
            T_t2c[:3, 3] = t_target2cam[i].flatten()
            T_t_in_base = T_w @ T_cam_in_wrist @ T_t2c
            targets.append(T_t_in_base[:3, 3])

        targets = np.array(targets)
        mean = targets.mean(axis=0)
        max_dev = np.max(np.linalg.norm(targets - mean, axis=1))

        results[method_name] = {
            "rpy_deg": [round(float(x), 2) for x in rpy],
            "trans": [round(float(x), 4) for x in T_cam_in_wrist[:3, 3]],
            "Z_table": round(float(mean[2]), 4),
            "target_mean": [round(float(x), 4) for x in mean],
            "max_dev_mm": round(float(max_dev * 1000), 1),
        }
        print(f"{method_name:12s}: RPY={rpy}° trans={T_cam_in_wrist[:3,3]} Z={mean[2]:.4f} max_dev={max_dev*1000:.1f}mm")

    except Exception as e:
        print(f"{method_name}: FAILED - {e}")

print()

# Find best method
best = min(results.items(), key=lambda x: x[1]["max_dev_mm"])
print(f"Best: {best[0]} (max_dev={best[1]['max_dev_mm']}mm)")

# Check if we need more data
if best[1]["max_dev_mm"] > 20:
    print()
    print("WARNING: Max deviation > 20mm. More rotational diversity needed.")
    print("Consider poses with wrist_roll spanning ±30° and wrist_flex spanning 40-90°")
else:
    print("Deviation acceptable. Saving to hand_eye.json...")
    # Save best
    K = K_data["camera_matrix"]
    result = {
        "T_cam_in_wrist": {
            "rpy": [round(np.radians(x), 4) for x in best[1]["rpy_deg"]],
            "translation": best[1]["trans"],
        },
        "camera": {
            "fx": K[0][0], "fy": K[1][1],
            "cx": K[0][2], "cy": K[1][2],
            "width": K_data["image_size"][0], "height": K_data["image_size"][1],
        },
        "Z_table": best[1]["Z_table"],
        "method": best[0],
        "num_poses": len(data),
        "max_deviation_mm": best[1]["max_dev_mm"],
    }
    with open(HAND_EYE_FILE, "w") as f:
        json.dump(result, f, indent=2)
    print("Saved.")
