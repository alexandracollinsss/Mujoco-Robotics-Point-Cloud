import mujoco
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import open3d as o3d
import tempfile, os
from typing import Optional, List, Tuple

# =============================================================================
# MUJOCO SCENE DEFINITION
# =============================================================================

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
      <geom type="sphere" size="0.35" rgba="0.85 0.15 0.15 1"/>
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

# =============================================================================
# MUJOCO UTILITIES
# =============================================================================

class MuJoCoEnvironment:
    def __init__(self, xml_string: str):
        self.xml_string = xml_string
        self.model, self.data = self._create_model_and_data()
    
    def _create_model_and_data(self) -> Tuple[mujoco.MjModel, mujoco.MjData]:
        xml_path = os.path.join(tempfile.gettempdir(), "custom_env.xml")
        with open(xml_path, "w") as f:
            f.write(self.xml_string)
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        return model, data
    
    def simulate_steps(self, num_steps: int = 50) -> None:
        for _ in range(num_steps):
            mujoco.mj_step(self.model, self.data)

class MuJoCoRenderer:
    def __init__(self, model: mujoco.MjModel, width: int, height: int):
        self.model = model
        self.width = width
        self.height = height
        self.renderer = mujoco.Renderer(model, width=width, height=height)
    
    def render_rgb_and_depth(self, data: mujoco.MjData, rgb_camera_name: str, 
                           depth_camera_name: str) -> Tuple[np.ndarray, np.ndarray]:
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
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        fovy = self.model.cam_fovy[cam_id] * np.pi / 180.0
        fy = self.height / (2.0 * np.tan(fovy / 2.0))
        fx = fy
        cx, cy = self.width / 2.0, self.height / 2.0
        return fx, fy, cx, cy

# =============================================================================
# POINT CLOUD PROCESSING
# =============================================================================

class PointCloudProcessor:
    @staticmethod
    def rgbd_to_pointcloud(rgb: np.ndarray, depth: np.ndarray, fx: float, fy: float, 
                          cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray]:
        h, w = depth.shape[:2]
        ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        zs = depth
        xs3 = (xs - cx) * zs / fx
        ys3 = (ys - cy) * zs / fy
        # Align with MuJoCo camera convention (camera looks down -Z)
        points = np.stack((xs3, -ys3, -zs), axis=-1).reshape(-1, 3)
        colors = rgb.reshape(-1, 3) / 255.0
        
        mask = zs.reshape(-1) > 1e-6
        return points[mask], colors[mask]
    
    @staticmethod
    def create_open3d_pointcloud(points: np.ndarray, colors: np.ndarray) -> o3d.geometry.PointCloud:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        return pcd

# =============================================================================
# SEGMENTATION AND OPEN VOCABULARY
# =============================================================================

class ColorSegmentation:
    @staticmethod
    def segment_by_color(points: np.ndarray, colors: np.ndarray, target_rgb: Tuple[float, float, float], 
                        tol: float = 0.12, min_s: float = 0.10, min_v: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        # Convert to HSV for hue-based matching robust to shading
        cols = np.clip(colors, 0.0, 1.0)
        cols_hsv = mcolors.rgb_to_hsv(cols)
        trg = np.array(target_rgb, dtype=float)
        trg_hsv = mcolors.rgb_to_hsv(trg.reshape(1, 3))[0]
        
        # Circular hue distance in [0,1]
        dh = np.abs(cols_hsv[:, 0] - trg_hsv[0])
        dh = np.minimum(dh, 1.0 - dh)
        # Use tolerance as hue band; require some saturation and brightness
        mask = (dh < tol) & (cols_hsv[:, 1] >= min_s) & (cols_hsv[:, 2] >= min_v)
        
        pts_flat = points.reshape(-1, 3)
        cols_flat = colors.reshape(-1, 3)
        return pts_flat[mask], cols_flat[mask]

class OpenVocabularyParser:
    COLOR_ALIASES = {
        "red": "red", "green": "lime", "blue": "blue", "yellow": "yellow",
        "cyan": "cyan", "magenta": "magenta", "orange": "orange", "purple": "purple",
        "pink": "pink", "white": "white", "black": "black", "gray": "gray", "grey": "gray",
    }
    
    @classmethod
    def parse_term(cls, term: str) -> Tuple[Tuple[float, float, float], float, float, float]:
        term_l = term.lower()
        
        # Default parameters
        tol = 0.12
        min_s = 0.10
        min_v = 0.05
        
        # Size/shape keywords adjust tolerance
        if any(w in term_l for w in ["small", "tiny"]):
            tol = 0.10
        if any(w in term_l for w in ["large", "big", "wide", "wider"]):
            tol = 0.18
        
        # Appearance modifiers
        if any(w in term_l for w in ["dark", "dim"]):
            min_v = 0.02
        if any(w in term_l for w in ["light", "pastel"]):
            min_s = 0.05
        if any(w in term_l for w in ["vivid", "saturated"]):
            min_s = max(min_s, 0.15)
        
        # Find color
        color_key = None
        for key in cls.COLOR_ALIASES:
            if key in term_l:
                color_key = cls.COLOR_ALIASES[key]
                break
        
        if color_key is None:
            # Fallback: try CSS4 color names
            for token in term_l.split():
                if token in mcolors.CSS4_COLORS:
                    color_key = token
                    break
        
        if color_key is None:
            # Default to green
            target_rgb = (0.1, 0.8, 0.1)
        else:
            rgb01 = mcolors.to_rgb(color_key)
            target_rgb = (float(rgb01[0]), float(rgb01[1]), float(rgb01[2]))
        
        return target_rgb, tol, min_s, min_v

# =============================================================================
# CAMERA CONTROL
# =============================================================================

def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll/2.0), np.sin(roll/2.0)
    cp, sp = np.cos(pitch/2.0), np.sin(pitch/2.0)
    cy, sy = np.cos(yaw/2.0), np.sin(yaw/2.0)
    qx = np.array([cr, sr, 0.0, 0.0])
    qy = np.array([cp, 0.0, sp, 0.0])
    qz = np.array([cy, 0.0, 0.0, sy])
    return quat_mul(qz, quat_mul(qy, qx))

class CameraController:
    def __init__(self, model: mujoco.MjModel, camera_names: List[str],
                 init_pos: Optional[np.ndarray] = None,
                 init_yaw_deg: float = 135.0,
                 init_pitch_deg: float = -25.0,
                 init_roll_deg: float = 0.0) -> None:
        self.model = model
        self.cam_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in camera_names]
        self.pos = np.array(init_pos if init_pos is not None else [3.0, -3.0, 3.0], dtype=float)
        self.yaw = np.deg2rad(init_yaw_deg)
        self.pitch = np.deg2rad(init_pitch_deg)
        self.roll = np.deg2rad(init_roll_deg)
        self.apply()
    
    def apply(self) -> None:
        q = quat_from_rpy(self.roll, self.pitch, self.yaw)
        for cam_id in self.cam_ids:
            base = cam_id * 3
            baseq = cam_id * 4
            self.model.cam_pos[base:base+3] = self.pos
            self.model.cam_quat[baseq:baseq+4] = q
    
    def translate_world(self, dx=0.0, dy=0.0, dz=0.0) -> None:
        self.pos += np.array([dx, dy, dz], dtype=float)
        self.apply()
    
    def rotate(self, dyaw=0.0, dpitch=0.0, droll=0.0) -> None:
        self.yaw += dyaw
        self.pitch += dpitch
        self.roll += droll
        self.apply()

# =============================================================================
# INTERACTIVE VIEWER
# =============================================================================

class InteractiveViewer:
    def __init__(self, env: MuJoCoEnvironment, renderer: MuJoCoRenderer,
                 rgb_camera_name: str, depth_camera_name: str):
        self.env = env
        self.renderer = renderer
        self.rgb_camera_name = rgb_camera_name
        self.depth_camera_name = depth_camera_name
        
        # Compute camera intrinsics
        self.fx, self.fy, self.cx, self.cy = renderer.compute_intrinsics(depth_camera_name)
        
        # Initialize point cloud
        rgb, depth = self.renderer.render_rgb_and_depth(env.data, rgb_camera_name, depth_camera_name)
        points, colors = PointCloudProcessor.rgbd_to_pointcloud(rgb, depth, self.fx, self.fy, self.cx, self.cy)
        self.pcd = PointCloudProcessor.create_open3d_pointcloud(points, colors)
        
        # Selection state
        self.pcd_sel = o3d.geometry.PointCloud()
        self.bbox = None
        self.sel_added = False
        self.sel_request = None
        
        # Camera controller
        self.ctrl = CameraController(env.model, [rgb_camera_name, depth_camera_name])
        
        # Movement parameters
        self.step_t = 0.2
        self.step_r = np.deg2rad(5.0)
    
    def refresh(self, vis_) -> bool:
        rgb, depth = self.renderer.render_rgb_and_depth(self.env.data, self.rgb_camera_name, self.depth_camera_name)
        points, colors = PointCloudProcessor.rgbd_to_pointcloud(rgb, depth, self.fx, self.fy, self.cx, self.cy)
        self.pcd.points = o3d.utility.Vector3dVector(points)
        self.pcd.colors = o3d.utility.Vector3dVector(colors)
        vis_.update_geometry(self.pcd)
        return True
    
    def show_selection(self, target_rgb: Tuple[float, float, float], tol: float = 0.12, 
                      min_s: float = 0.10, min_v: float = 0.05) -> bool:
        pts = np.asarray(self.pcd.points)
        cols = np.asarray(self.pcd.colors)
        sel_pts, _ = ColorSegmentation.segment_by_color(pts, cols, target_rgb, tol, min_s, min_v)
        print(f"Segmentation request {target_rgb}: {len(sel_pts)} points")
        
        if sel_pts.size == 0:
            # Auto-relax once
            tol2 = min(tol + 0.06, 0.25)
            min_s2 = max(min_s * 0.5, 0.02)
            min_v2 = max(min_v * 0.5, 0.02)
            sel_pts, _ = ColorSegmentation.segment_by_color(pts, cols, target_rgb, tol2, min_s2, min_v2)
            print(f"Auto-relax -> tol={tol2:.2f}, min_s={min_s2:.2f}, min_v={min_v2:.2f}: {len(sel_pts)} points")
            if sel_pts.size == 0:
                return True
        
        # Update selection visualization
        self.pcd_sel.points = o3d.utility.Vector3dVector(sel_pts)
        self.pcd_sel.colors = o3d.utility.Vector3dVector(np.repeat([[1.0, 1.0, 0.0]], len(sel_pts), axis=0))
        
        if not self.sel_added:
            self.vis.add_geometry(self.pcd_sel)
            self.sel_added = True
        else:
            self.vis.update_geometry(self.pcd_sel)
        
        # Update bounding box
        if self.bbox is not None:
            self.vis.remove_geometry(self.bbox, reset_bounding_box=False)
        self.bbox = o3d.geometry.AxisAlignedBoundingBox.create_from_points(o3d.utility.Vector3dVector(sel_pts))
        self.bbox.color = (1.0, 0.0, 1.0)
        self.vis.add_geometry(self.bbox)
        
        return True
    
    def clear_selection(self, vis_) -> bool:
        print("Clear selection")
        if self.bbox is not None:
            vis_.remove_geometry(self.bbox, reset_bounding_box=False)
            self.bbox = None
        if self.sel_added:
            try:
                vis_.remove_geometry(self.pcd_sel, reset_bounding_box=False)
            except Exception:
                pass
            self.sel_added = False
        return True
    
    def request_selection(self, rgb_target: Tuple[float, float, float], tol: float, min_s: float, min_v: float) -> None:
        self.sel_request = (rgb_target, tol, min_s, min_v)
    
    def animation_callback(self, vis_) -> None:
        # Always refresh the base cloud
        self.refresh(vis_)
        # Apply any pending selection
        if self.sel_request is not None:
            rgb_t, tol_t, ms_t, mv_t = self.sel_request
            self.show_selection(rgb_t, tol_t, ms_t, mv_t)
            self.sel_request = None
    
    def setup_key_callbacks(self, vis):
        self.vis = vis  # Store reference for callbacks
        
        # Movement callbacks
        def make_movement_cb(move=None, rot=None):
            def _cb(v):
                if move is not None:
                    print(f"Move {move}")
                    self.ctrl.translate_world(**move)
                if rot is not None:
                    print(f"Rotate {rot}")
                    self.ctrl.rotate(**rot)
                mujoco.mj_forward(self.env.model, self.env.data)
                return True
            return _cb
        
        # Translation keys: WASD (xy), QE (z)
        movement_keys = [
            ('W', {"dx":  self.step_t}), ('S', {"dx": -self.step_t}),
            ('A', {"dy": -self.step_t}), ('D', {"dy":  self.step_t}),
            ('Q', {"dz":  self.step_t}), ('E', {"dz": -self.step_t}),
        ]
        
        for key_upper, move in movement_keys:
            vis.register_key_callback(ord(key_upper), make_movement_cb(move=move))
            vis.register_key_callback(ord(key_upper.lower()), make_movement_cb(move=move))
        
        # Rotation keys: I/K pitch, J/L yaw, U/O roll
        rotation_keys = [
            ('J', {"dyaw":  self.step_r}), ('L', {"dyaw": -self.step_r}),
            ('I', {"dpitch":  self.step_r}), ('K', {"dpitch": -self.step_r}),
            ('U', {"droll":  self.step_r}), ('O', {"droll": -self.step_r}),
        ]
        
        for key_upper, rot in rotation_keys:
            vis.register_key_callback(ord(key_upper), make_movement_cb(rot=rot))
            vis.register_key_callback(ord(key_upper.lower()), make_movement_cb(rot=rot))
        
        # Segmentation presets: 1=green cylinder, 2=red sphere, 0=clear
        preset_keys = [
            ('1', lambda v: (self.request_selection((0.1, 0.7, 0.3), 0.12, 0.10, 0.05), True)[1]),
            ('2', lambda v: (self.request_selection((0.85, 0.15, 0.15), 0.12, 0.10, 0.05), True)[1]),
            ('0', self.clear_selection),
        ]
        
        for key, fn in preset_keys:
            vis.register_key_callback(ord(key), fn)
        
        # Open-vocabulary text input
        def open_vocab_callback(v):
            try:
                term = input("Enter a term (e.g., 'green cylinder', 'red sphere'): ").strip()
            except EOFError:
                return True
            if not term:
                return True
            rgb_target, tol, min_s, min_v = OpenVocabularyParser.parse_term(term)
            print(f"Open-vocab term='{term}' -> rgb={rgb_target}, tol={tol}, s>={min_s}, v>={min_v}")
            self.request_selection(rgb_target, tol, min_s, min_v)
            return True
        
        vis.register_key_callback(ord('T'), open_vocab_callback)
        vis.register_key_callback(ord('t'), open_vocab_callback)
        
        # Utility keys
        def quit_callback(v):
            print("Closing viewer")
            vis.close()
            return False
        
        def save_callback(v):
            o3d.io.write_point_cloud("mujoco_rgbd_cloud.ply", self.pcd)
            print("Saved point cloud to mujoco_rgbd_cloud.ply")
            return True
        
        vis.register_key_callback(ord('X'), quit_callback)
        vis.register_key_callback(ord('x'), quit_callback)
        vis.register_key_callback(ord('P'), save_callback)
        vis.register_key_callback(ord('p'), save_callback)
    
    def run(self):
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="MuJoCo RGBD Point Cloud", width=960, height=720)
        vis.add_geometry(self.pcd)
        
        self.setup_key_callbacks(vis)
        vis.register_animation_callback(self.animation_callback)
        
        vis.run()

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def show_rgb_depth(rgb: np.ndarray, depth: np.ndarray) -> None:
    plt.subplot(1, 2, 1)
    plt.imshow(rgb)
    plt.title("RGB")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.imshow(depth, cmap="jet")
    plt.title("Depth")
    plt.axis("off")
    plt.show()

# =============================================================================
# MAIN APPLICATION
# =============================================================================

def main() -> None:
    # Configuration
    WIDTH, HEIGHT = 320, 240
    RGB_CAMERA_NAME = "rgb_cam"
    DEPTH_CAMERA_NAME = "depth_cam"
    
    print("Initializing MuJoCo environment...")
    env = MuJoCoEnvironment(MUJOCO_XML)
    env.simulate_steps(num_steps=50)
    
    print("Setting up renderer...")
    renderer = MuJoCoRenderer(env.model, WIDTH, HEIGHT)
    
    # Show static RGB/Depth preview
    print("Rendering static preview...")
    rgb, depth = renderer.render_rgb_and_depth(env.data, RGB_CAMERA_NAME, DEPTH_CAMERA_NAME)
    show_rgb_depth(rgb, depth)
    
    # Create and save initial point cloud
    fx, fy, cx, cy = renderer.compute_intrinsics(DEPTH_CAMERA_NAME)
    points, colors = PointCloudProcessor.rgbd_to_pointcloud(rgb, depth, fx, fy, cx, cy)
    pcd = PointCloudProcessor.create_open3d_pointcloud(points, colors)
    print(f"Point cloud has {len(points)} points")
    
    # Launch interactive viewer
    print("Launching interactive viewer...")
    print("Controls:")
    print("  WASD/QE: Move camera")
    print("  IJKL/UO: Rotate camera")
    print("  1: Select green cylinder")
    print("  2: Select red sphere")
    print("  0: Clear selection")
    print("  T: Open vocabulary input")
    print("  P: Save point cloud")
    print("  X: Quit")
    
    try:
        viewer = InteractiveViewer(env, renderer, RGB_CAMERA_NAME, DEPTH_CAMERA_NAME)
        viewer.run()
    except Exception as e:
        print(f"Interactive viewer error: {e}")
    
    # Save final point cloud
    o3d.io.write_point_cloud("mujoco_rgbd_cloud.ply", pcd)
    print("Saved point cloud to mujoco_rgbd_cloud.ply")

if __name__ == "__main__":
    main()
