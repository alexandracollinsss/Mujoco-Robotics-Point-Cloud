"""MuJoCo utilities for environment management and rendering."""

import mujoco
import numpy as np
import tempfile
import os
from typing import Tuple


class MuJoCoEnvironment:
    """Manages MuJoCo physics environment creation and simulation."""
    
    def __init__(self, xml_string: str):
        """Initialize environment from XML string.
        
        Args:
            xml_string: MuJoCo XML scene definition
        """
        self.xml_string = xml_string
        self.model, self.data = self._create_model_and_data()
    
    def _create_model_and_data(self) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        """Create MuJoCo model and data from XML string."""
        xml_path = os.path.join(tempfile.gettempdir(), "custom_env.xml")
        with open(xml_path, "w") as f:
            f.write(self.xml_string)
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        return model, data
    
    def simulate_steps(self, num_steps: int = 50) -> None:
        """Run physics simulation for specified number of steps.
        
        Args:
            num_steps: Number of simulation steps to run
        """
        for _ in range(num_steps):
            mujoco.mj_step(self.model, self.data)


class MuJoCoRenderer:
    """Handles MuJoCo rendering for RGB and depth images."""
    
    def __init__(self, model: mujoco.MjModel, width: int, height: int):
        """Initialize renderer with specified dimensions.
        
        Args:
            model: MuJoCo model
            width: Render width in pixels
            height: Render height in pixels
        """
        self.model = model
        self.width = width
        self.height = height
        self.renderer = mujoco.Renderer(model, width=width, height=height)
    
    def render_rgb_and_depth(self, data: mujoco.MjData, rgb_camera_name: str, 
                           depth_camera_name: str) -> Tuple[np.ndarray, np.ndarray]:
        """Render RGB and depth images from specified cameras.
        
        Args:
            data: MuJoCo data
            rgb_camera_name: Name of RGB camera
            depth_camera_name: Name of depth camera
            
        Returns:
            Tuple of (rgb_image, depth_image)
        """
        # Render depth
        self.renderer.update_scene(data, camera=depth_camera_name)
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        
        # Render RGB
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(data, camera=rgb_camera_name)
        rgb = self.renderer.render().copy()
        
        return rgb, depth
    
    def compute_intrinsics(self, camera_name: str) -> Tuple[float, float, float, float]:
        """Compute camera intrinsic parameters.
        
        Args:
            camera_name: Name of camera
            
        Returns:
            Tuple of (fx, fy, cx, cy) intrinsic parameters
        """
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        fovy = self.model.cam_fovy[cam_id] * np.pi / 180.0
        fy = self.height / (2.0 * np.tan(fovy / 2.0))
        fx = fy
        cx, cy = self.width / 2.0, self.height / 2.0
        return fx, fy, cx, cy 