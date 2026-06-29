"""SO101 Arm Kinematics — URDF-based forward and inverse kinematics.

Joint chain from SO101 URDF (Argo-Robot/controls models/so101/so101.urdf):
  base_link → shoulder_pan → shoulder_link → shoulder_lift → upper_arm_link
  → elbow_flex → lower_arm_link → wrist_flex → wrist_link
  → wrist_roll → gripper_link → gripper_frame_joint(fixed) → gripper_frame_link

Motors: 1=shoulder_pan, 2=shoulder_lift, 3=elbow_flex, 4=wrist_flex, 5=wrist_roll.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

# Joint origins extracted from SO101 URDF (Argo-Robot/controls)
# Each origin is the fixed transform from parent link to joint frame.
# The joint then rotates about local Z axis by the motor angle.
JOINT_ORIGINS = [
    # shoulder_pan: base_link → shoulder_link
    {"xyz": (0.0388353, -8.97657e-09, 0.0624), "rpy": (np.pi, 0, -np.pi)},
    # shoulder_lift: shoulder_link → upper_arm_link
    {"xyz": (-0.0303992, -0.0182778, -0.0542), "rpy": (-np.pi/2, -np.pi/2, 0)},
    # elbow_flex: upper_arm_link → lower_arm_link
    {"xyz": (-0.11257, -0.028, 0.0), "rpy": (0, 0, np.pi/2)},
    # wrist_flex: lower_arm_link → wrist_link
    {"xyz": (-0.1349, 0.0052, 0.0), "rpy": (0, 0, -np.pi/2)},
    # wrist_roll: wrist_link → gripper_link
    {"xyz": (0.0, -0.0611, 0.0181), "rpy": (np.pi/2, 0.0486795, np.pi)},
]

# Fixed transform from gripper_link to tool tip (gripper_frame_link)
GRIPPER_ORIGIN = (-0.0079, -0.000218121, -0.0981274)  # xyz in meters
GRIPPER_RPY = (0, np.pi, 0)  # rpy from URDF gripper_frame_joint

# Joint limits in motor degrees
JOINT_LIMITS_DEG = [
    (-150, 150),   # shoulder_pan
    (-180, 180),   # shoulder_lift
    (-180, 180),   # elbow_flex
    (-180, 180),   # wrist_flex
    (-180, 180),   # wrist_roll
]


def _origin_transform(xyz, rpy):
    """4x4 homogeneous transform from xyz translation and rpy rotation."""
    T = np.eye(4)
    T[:3, :3] = R.from_euler('xyz', rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def _rot_z(theta):
    """4x4 homogeneous rotation about Z axis by theta radians."""
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(np.array([0, 0, 1]) * theta).as_matrix()
    return T


def _rpy_to_rot(rpy):
    """Convert roll-pitch-yaw (radians) to 3x3 rotation matrix."""
    return R.from_euler('xyz', rpy).as_matrix()


def _compute_fk(joint_angles_rad, target_link="gripper_link"):
    """Internal: compute 4x4 FK transform for given radians.

    Args:
        joint_angles_rad: 5 joint angles in radians.
        target_link: "gripper_link" (wrist) or "gripper_frame_link" (tool tip).

    Returns:
        4x4 numpy array.
    """
    T = np.eye(4)

    for i in range(5):
        origin = JOINT_ORIGINS[i]
        T = T @ _origin_transform(origin["xyz"], origin["rpy"])
        T = T @ _rot_z(joint_angles_rad[i])

    if target_link == "gripper_frame_link":
        T = T @ _origin_transform(GRIPPER_ORIGIN, GRIPPER_RPY)

    return T


def forward_kinematics(joint_angles_deg, with_gripper=False):
    """Compute forward kinematics for 5 joint angles (degrees).

    Args:
        joint_angles_deg: [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll]
        with_gripper: If True, return tool tip (gripper_frame_link) pose.

    Returns:
        dict with position (x,y,z) in meters, rotation (3x3), and transform (4x4).
    """
    angles_rad = np.radians(joint_angles_deg[:5])
    target = "gripper_frame_link" if with_gripper else "gripper_link"
    T = _compute_fk(angles_rad, target)

    return {
        "position": (float(T[0, 3]), float(T[1, 3]), float(T[2, 3])),
        "rotation": T[:3, :3],
        "transform": T,
    }


def inverse_kinematics(target_xyz, initial_angles_deg, max_iter=500, lr=0.5, tol=1e-4,
                       with_gripper=False):
    """Jacobian pseudo-inverse IK for 5-DOF arm with joint limits.

    Args:
        target_xyz: (x, y, z) target position in meters (base_link frame).
        initial_angles_deg: [pan, lift, elbow, flex, roll] starting guess.
        max_iter: Maximum iterations.
        lr: Learning rate (step size).
        tol: Convergence tolerance in meters.
        with_gripper: If True, target is for tool tip (gripper_frame_link).
                      If False (default), target is for wrist (gripper_link).

    Returns:
        Joint angles in degrees, or None if not converged.
    """
    target = np.array(target_xyz, dtype=float)
    angles = np.array(initial_angles_deg[:5], dtype=float)
    delta = 1e-4  # for numerical Jacobian
    target_link = "gripper_frame_link" if with_gripper else "gripper_link"

    # Clamp initial guess to joint limits
    for i in range(5):
        lo, hi = JOINT_LIMITS_DEG[i]
        angles[i] = np.clip(angles[i], lo + 0.5, hi - 0.5)

    for _ in range(max_iter):
        angles_rad = np.radians(angles)
        T = _compute_fk(angles_rad, target_link)
        current = T[:3, 3]
        error = target - current

        if np.linalg.norm(error) < tol:
            result = [float(np.clip(angles[i], *JOINT_LIMITS_DEG[i])) for i in range(5)]
            return result

        # Numerical Jacobian (3x5)
        J = np.zeros((3, 5))
        for i in range(5):
            perturbed = angles_rad.copy()
            perturbed[i] += delta
            T_pert = _compute_fk(perturbed, target_link)
            J[:, i] = (T_pert[:3, 3] - current) / delta

        # Damped pseudo-inverse
        lamb = 0.01
        JTJ = J.T @ J
        d_angles_rad = np.linalg.solve(JTJ + lamb * np.eye(5), J.T @ error)
        angles += np.degrees(d_angles_rad) * lr

        # Clamp to joint limits at each iteration
        for i in range(5):
            lo, hi = JOINT_LIMITS_DEG[i]
            angles[i] = np.clip(angles[i], lo, hi)

    return None
