#!/bin/bash
# Convenience script to run MuJoCo RGBD Point Cloud Viewer

echo "Starting MuJoCo RGBD Point Cloud Viewer..."

# Activate virtual environment
source .venv/bin/activate

# Set MuJoCo backend for macOS
export MUJOCO_GL=glfw

# Run the viewer
python mujoco_rgbd_pointcloud/main.py 