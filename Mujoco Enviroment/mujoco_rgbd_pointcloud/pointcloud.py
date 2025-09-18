"""Point cloud processing and color-based segmentation utilities."""

import numpy as np
import open3d as o3d
from matplotlib import colors as mcolors
from typing import Tuple


class PointCloudProcessor:
    """Utilities for converting RGBD data to 3D point clouds."""
    
    @staticmethod
    def rgbd_to_pointcloud(rgb: np.ndarray, depth: np.ndarray, fx: float, fy: float, 
                          cx: float, cy: float) -> Tuple[np.ndarray, np.ndarray]:
        """Convert RGBD image to 3D point cloud.
        
        Args:
            rgb: RGB image array
            depth: Depth image array
            fx, fy: Focal lengths
            cx, cy: Principal point coordinates
            
        Returns:
            Tuple of (points, colors) arrays
        """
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
        """Create Open3D point cloud from points and colors.
        
        Args:
            points: 3D point coordinates
            colors: RGB color values
            
        Returns:
            Open3D PointCloud object
        """
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        return pcd


class ColorSegmentation:
    """HSV-based color segmentation for point clouds."""
    
    @staticmethod
    def segment_by_color(points: np.ndarray, colors: np.ndarray, target_rgb: Tuple[float, float, float], 
                        tol: float = 0.12, min_s: float = 0.10, min_v: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        """Segment points by color using HSV-based matching.
        
        Args:
            points: 3D point coordinates
            colors: RGB color values
            target_rgb: Target color as RGB tuple
            tol: Hue tolerance for matching
            min_s: Minimum saturation threshold
            min_v: Minimum value (brightness) threshold
            
        Returns:
            Tuple of (selected_points, selected_colors)
        """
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