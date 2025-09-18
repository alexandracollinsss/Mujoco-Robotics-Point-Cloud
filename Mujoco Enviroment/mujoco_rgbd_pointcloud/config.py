"""Configuration constants for MuJoCo RGBD Point Cloud Viewer."""

# Rendering parameters
WIDTH = 320
HEIGHT = 240
RGB_CAMERA_NAME = "rgb_cam"
DEPTH_CAMERA_NAME = "depth_cam"

# Camera control parameters
STEP_TRANSLATION = 0.2
STEP_ROTATION_DEG = 5.0

# Default camera pose
DEFAULT_CAMERA_POS = [3.0, -3.0, 3.0]
DEFAULT_YAW_DEG = 135.0
DEFAULT_PITCH_DEG = -25.0
DEFAULT_ROLL_DEG = 0.0

# Segmentation parameters
DEFAULT_HUE_TOLERANCE = 0.12
DEFAULT_MIN_SATURATION = 0.10
DEFAULT_MIN_VALUE = 0.05

# MuJoCo scene definition
MUJOCO_XML = """
<mujoco model="custom_env">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 -9.81"/>

  <worldbody>
    <!-- Ground -->
    <geom name="ground" type="plane" size="5 5 0.1" rgba="0.2 0.3 0.2 1"/>

    <!-- Lighting -->
    <light name="sun" pos="0 0 10" dir="0 0 -1" directional="true" diffuse="1 1 1" specular="0.2 0.2 0.2"/>
    <light name="fill" pos="3 -3 5" dir="-0.6 0.6 -1" directional="true" diffuse="0.6 0.6 0.6" specular="0.1 0.1 0.1"/>

    <!-- Objects (only green cylinder and red sphere) -->
    <body name="sphere_red" pos="-0.5 -0.5 2.5">
      <freejoint/>
      <geom type="sphere" size="5" rgba="0.85 0.15 0.15 1"/>
    </body>
    <body name="cylinder_green" pos="0 -1 4">
      <freejoint/>
      <geom type="cylinder" size="0.15 0.3" rgba="0.1 0.7 0.3 1"/>
    </body>

    <!-- Cameras: separate RGB and Depth (same pose) -->
    <camera name="rgb_cam"   pos="3 -3 3" quat="0.6533 0.2706 0.6533 0.2706" fovy="70"/>
    <camera name="depth_cam" pos="3 -3 3" quat="0.6533 0.2706 0.6533 0.2706" fovy="70"/>
  </worldbody>

</mujoco>
""" 