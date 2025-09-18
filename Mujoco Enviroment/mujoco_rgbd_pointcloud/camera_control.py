"""Camera control utilities for interactive 3D navigation."""

import mujoco
import numpy as np
from typing import List, Optional

try:
    from .config import (
        DEFAULT_CAMERA_POS, DEFAULT_YAW_DEG, DEFAULT_PITCH_DEG, DEFAULT_ROLL_DEG,
        STEP_TRANSLATION, STEP_ROTATION_DEG
    )
except ImportError:
    from mujoco_rgbd_pointcloud.config import (
        DEFAULT_CAMERA_POS, DEFAULT_YAW_DEG, DEFAULT_PITCH_DEG, DEFAULT_ROLL_DEG,
        STEP_TRANSLATION, STEP_ROTATION_DEG
    )


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions.
    
    Args:
        q1, q2: Quaternions as [w, x, y, z]
        
    Returns:
        Product quaternion
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Create quaternion from roll-pitch-yaw angles.
    
    Args:
        roll, pitch, yaw: Euler angles in radians
        
    Returns:
        Quaternion as [w, x, y, z]
    """
    cr, sr = np.cos(roll/2.0), np.sin(roll/2.0)
    cp, sp = np.cos(pitch/2.0), np.sin(pitch/2.0)
    cy, sy = np.cos(yaw/2.0), np.sin(yaw/2.0)
    qx = np.array([cr, sr, 0.0, 0.0])
    qy = np.array([cp, 0.0, sp, 0.0])
    qz = np.array([cy, 0.0, 0.0, sy])
    return quat_mul(qz, quat_mul(qy, qx))


class CameraController:
    """Interactive camera controller for MuJoCo cameras."""
    
    def __init__(self, model: mujoco.MjModel, camera_names: List[str],
                 init_pos: Optional[np.ndarray] = None,
                 init_yaw_deg: float = DEFAULT_YAW_DEG,
                 init_pitch_deg: float = DEFAULT_PITCH_DEG,
                 init_roll_deg: float = DEFAULT_ROLL_DEG) -> None:
        """Initialize camera controller.
        
        Args:
            model: MuJoCo model
            camera_names: List of camera names to control
            init_pos: Initial camera position
            init_yaw_deg: Initial yaw angle in degrees
            init_pitch_deg: Initial pitch angle in degrees
            init_roll_deg: Initial roll angle in degrees
        """
        self.model = model
        self.cam_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in camera_names]
        self.pos = np.array(init_pos if init_pos is not None else DEFAULT_CAMERA_POS, dtype=float)
        self.yaw = np.deg2rad(init_yaw_deg)
        self.pitch = np.deg2rad(init_pitch_deg)
        self.roll = np.deg2rad(init_roll_deg)
        self.apply()
    
    def apply(self) -> None:
        """Apply current pose to all controlled cameras."""
        q = quat_from_rpy(self.roll, self.pitch, self.yaw)
        for cam_id in self.cam_ids:
            base = cam_id * 3
            baseq = cam_id * 4
            self.model.cam_pos[base:base+3] = self.pos
            self.model.cam_quat[baseq:baseq+4] = q
    
    def translate_world(self, dx=0.0, dy=0.0, dz=0.0) -> None:
        """Translate camera in world coordinates.
        
        Args:
            dx, dy, dz: Translation deltas
        """
        self.pos += np.array([dx, dy, dz], dtype=float)
        self.apply()
    
    def rotate(self, dyaw=0.0, dpitch=0.0, droll=0.0) -> None:
        """Rotate camera by specified angles.
        
        Args:
            dyaw, dpitch, droll: Rotation deltas in radians
        """
        self.yaw += dyaw
        self.pitch += dpitch
        self.roll += droll
        self.apply() 