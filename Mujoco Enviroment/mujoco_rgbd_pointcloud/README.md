# MuJoCo RGBD Point Cloud Viewer

A real-time 3D point cloud visualization system using MuJoCo physics simulation with interactive camera control and open-vocabulary object segmentation.

## Features

- **Real-time RGBD rendering** from MuJoCo physics simulation
- **3D point cloud reconstruction** with camera intrinsics
- **Interactive camera control** with keyboard shortcuts
- **Open-vocabulary segmentation** using natural language terms
- **3D bounding box visualization** for selected objects
- **HSV-based color matching** robust to lighting variations

## Installation

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install "numpy<2" "mujoco==3.2.2" "open3d==0.19.0" "glfw==2.7.0" matplotlib

# Set MuJoCo backend (macOS)
export MUJOCO_GL=glfw
```

## Usage

```bash
# Run from parent directory
cd "/Users/alexandracollins/IPRL Interview"
python mujoco_rgbd_pointcloud/main.py

# Or as a module
python -m mujoco_rgbd_pointcloud.main
```

## Controls

### Camera Movement
- **WASD/QE**: Move camera (translate)
- **IJKL/UO**: Rotate camera (pitch/yaw/roll)
- **Mouse wheel**: Zoom in/out

### Object Segmentation
- **T**: Open vocabulary input (type "green cylinder", "red sphere", etc.)
- **C**: Clear selection

### Utility
- **P**: Save point cloud to PLY file
- **X**: Quit viewer

## Architecture

```
mujoco_rgbd_pointcloud/
├── __init__.py          # Package initialization
├── main.py             # Main entry point
├── config.py           # Configuration constants
├── mujoco_utils.py     # MuJoCo environment and rendering
├── pointcloud.py       # Point cloud processing and segmentation
├── vocabulary.py       # Open vocabulary parsing
├── camera_control.py   # Interactive camera control
├── viewer.py           # Open3D visualization
└── utils.py            # Utility functions
```

## Components

- **MuJoCoEnvironment**: Manages physics simulation
- **MuJoCoRenderer**: Handles RGB/depth rendering
- **PointCloudProcessor**: Converts RGBD to 3D points
- **ColorSegmentation**: HSV-based color matching
- **OpenVocabularyParser**: Natural language term parsing
- **CameraController**: Interactive camera movement
- **InteractiveViewer**: Real-time 3D visualization

## Author

Alexandra Collins - IPRL Interview Project 