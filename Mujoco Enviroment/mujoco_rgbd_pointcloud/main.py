#!/usr/bin/env python3
"""
MuJoCo RGBD Point Cloud Viewer - Main Entry Point

A real-time 3D point cloud visualization system using MuJoCo physics simulation,
with interactive camera control and open-vocabulary object segmentation.

Usage:
    python main.py
    python -m mujoco_rgbd_pointcloud.main
"""

import sys
import os
import open3d as o3d

# Add parent directory to path for direct execution
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mujoco_rgbd_pointcloud.config import MUJOCO_XML, WIDTH, HEIGHT, RGB_CAMERA_NAME, DEPTH_CAMERA_NAME
from mujoco_rgbd_pointcloud.mujoco_utils import MuJoCoEnvironment, MuJoCoRenderer
from mujoco_rgbd_pointcloud.pointcloud import PointCloudProcessor
from mujoco_rgbd_pointcloud.viewer import InteractiveViewer
from mujoco_rgbd_pointcloud.utils import show_rgb_depth


def main() -> None:
    """Main application entry point."""
    print("=" * 60)
    print("MuJoCo RGBD Point Cloud Viewer")
    print("=" * 60)
    
    # Initialize MuJoCo environment
    print("Initializing MuJoCo environment...")
    env = MuJoCoEnvironment(MUJOCO_XML)
    env.simulate_steps(num_steps=50)
    print(f"✓ Environment created with {env.model.nbody} bodies")
    
    # Set up renderer
    print("Setting up renderer...")
    renderer = MuJoCoRenderer(env.model, WIDTH, HEIGHT)
    print(f"✓ Renderer initialized ({WIDTH}x{HEIGHT})")
    
    # Show static RGB/Depth preview
    print("Rendering static preview...")
    rgb, depth = renderer.render_rgb_and_depth(env.data, RGB_CAMERA_NAME, DEPTH_CAMERA_NAME)
    show_rgb_depth(rgb, depth)
    
    # Create and save initial point cloud
    print("Processing point cloud...")
    fx, fy, cx, cy = renderer.compute_intrinsics(DEPTH_CAMERA_NAME)
    points, colors = PointCloudProcessor.rgbd_to_pointcloud(rgb, depth, fx, fy, cx, cy)
    pcd = PointCloudProcessor.create_open3d_pointcloud(points, colors)
    print(f"✓ Point cloud created with {len(points)} points")
    
    # Display controls
    print("\n" + "=" * 60)
    print("INTERACTIVE CONTROLS")
    print("=" * 60)
    print("Camera Movement:")
    print("  WASD/QE: Move camera (translate)")
    print("  IJKL/UO: Rotate camera (pitch/yaw/roll)")
    print("  Mouse wheel: Zoom in/out")
    print()
    print("Object Segmentation:")
    print("  T: Open vocabulary input (type 'green cylinder', 'red sphere', etc.)")
    print("  C: Clear selection")
    print()
    print("Utility:")
    print("  P: Save point cloud to PLY file")
    print("  X: Quit viewer")
    print("=" * 60)
    
    # Launch interactive viewer
    print("Launching interactive viewer...")
    try:
        viewer = InteractiveViewer(env, renderer, RGB_CAMERA_NAME, DEPTH_CAMERA_NAME)
        viewer.run()
    except Exception as e:
        print(f"✗ Interactive viewer error: {e}")
        print("This may be due to OpenGL/display issues on your system.")
    
    # Save final point cloud
    print("Saving final point cloud...")
    o3d.io.write_point_cloud("mujoco_rgbd_cloud.ply", pcd)
    print("✓ Point cloud saved to mujoco_rgbd_cloud.ply")
    print("\nThank you for using MuJoCo RGBD Point Cloud Viewer!")


if __name__ == "__main__":
    main() 