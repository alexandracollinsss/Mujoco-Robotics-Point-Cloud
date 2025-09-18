"""Interactive 3D viewer with Open3D for point cloud visualization."""

import mujoco
import numpy as np
import open3d as o3d
from typing import Tuple

try:
    from .config import STEP_TRANSLATION, STEP_ROTATION_DEG
    from .mujoco_utils import MuJoCoEnvironment, MuJoCoRenderer
    from .pointcloud import PointCloudProcessor, ColorSegmentation
    from .vocabulary import OpenVocabularyParser
    from .camera_control import CameraController
except ImportError:
    from mujoco_rgbd_pointcloud.config import STEP_TRANSLATION, STEP_ROTATION_DEG
    from mujoco_rgbd_pointcloud.mujoco_utils import MuJoCoEnvironment, MuJoCoRenderer
    from mujoco_rgbd_pointcloud.pointcloud import PointCloudProcessor, ColorSegmentation
    from mujoco_rgbd_pointcloud.vocabulary import OpenVocabularyParser
    from mujoco_rgbd_pointcloud.camera_control import CameraController


class InteractiveViewer:
    """Interactive 3D point cloud viewer with real-time camera control and open-vocabulary segmentation."""
    
    def __init__(self, env: MuJoCoEnvironment, renderer: MuJoCoRenderer,
                 rgb_camera_name: str, depth_camera_name: str):
        """Initialize the interactive viewer.
        
        Args:
            env: MuJoCo environment
            renderer: MuJoCo renderer
            rgb_camera_name: Name of RGB camera
            depth_camera_name: Name of depth camera
        """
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
        self.step_t = STEP_TRANSLATION
        self.step_r = np.deg2rad(STEP_ROTATION_DEG)
    
    def refresh(self, vis_) -> bool:
        """Refresh the point cloud with current camera view.
        
        Args:
            vis_: Open3D visualizer instance
            
        Returns:
            True to continue animation
        """
        rgb, depth = self.renderer.render_rgb_and_depth(self.env.data, self.rgb_camera_name, self.depth_camera_name)
        points, colors = PointCloudProcessor.rgbd_to_pointcloud(rgb, depth, self.fx, self.fy, self.cx, self.cy)
        self.pcd.points = o3d.utility.Vector3dVector(points)
        self.pcd.colors = o3d.utility.Vector3dVector(colors)
        vis_.update_geometry(self.pcd)
        return True
    
    def show_selection(self, target_rgb: Tuple[float, float, float], tol: float = 0.12, 
                      min_s: float = 0.10, min_v: float = 0.05) -> bool:
        """Show segmented points with bounding box.
        
        Args:
            target_rgb: Target RGB color
            tol: Hue tolerance
            min_s: Minimum saturation
            min_v: Minimum value
            
        Returns:
            True if successful
        """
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
        """Clear current selection.
        
        Args:
            vis_: Open3D visualizer instance
            
        Returns:
            True if successful
        """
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
        """Queue a selection request for the animation callback.
        
        Args:
            rgb_target: Target RGB color
            tol: Hue tolerance
            min_s: Minimum saturation
            min_v: Minimum value
        """
        self.sel_request = (rgb_target, tol, min_s, min_v)
    
    def animation_callback(self, vis_) -> None:
        """Animation callback for continuous updates.
        
        Args:
            vis_: Open3D visualizer instance
        """
        # Always refresh the base cloud
        self.refresh(vis_)
        # Apply any pending selection
        if self.sel_request is not None:
            rgb_t, tol_t, ms_t, mv_t = self.sel_request
            self.show_selection(rgb_t, tol_t, ms_t, mv_t)
            self.sel_request = None
    
    def setup_key_callbacks(self, vis):
        """Set up keyboard callbacks for interaction.
        
        Args:
            vis: Open3D visualizer instance
        """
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
        
        # Clear selection with C key
        def clear_callback(v):
            self.clear_selection(v)
            return True
        
        vis.register_key_callback(ord('C'), clear_callback)
        vis.register_key_callback(ord('c'), clear_callback)
        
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
        """Run the interactive viewer."""
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="MuJoCo RGBD Point Cloud", width=960, height=720)
        vis.add_geometry(self.pcd)
        
        self.setup_key_callbacks(vis)
        vis.register_animation_callback(self.animation_callback)
        
        vis.run() 