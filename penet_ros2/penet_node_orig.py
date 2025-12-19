#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import types
import argparse
from types import SimpleNamespace
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

import rclpy
from rclpy.node import Node

from std_msgs.msg import Header
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py import point_cloud2
from builtin_interfaces.msg import Time

from cv_bridge import CvBridge

import message_filters

# -----------------------------
# Torch / TorchVision (optional)
# -----------------------------
import torch

# -----------------------------
# Allowlist training-time class referenced by checkpoint: metrics.Result
# This must exist BEFORE torch.load(..., weights_only=True).
# -----------------------------
if "metrics" not in sys.modules:
    sys.modules["metrics"] = types.ModuleType("metrics")

if not hasattr(sys.modules["metrics"], "Result"):
    Result = type("Result", (), {})
    Result.__module__ = "metrics"  # critical: makes it GLOBAL metrics.Result
    sys.modules["metrics"].Result = Result
else:
    Result = sys.modules["metrics"].Result

try:
    torch.serialization.add_safe_globals([Result, argparse.Namespace])
except Exception:
    pass

# -----------------------------
# Torchvision Mask R-CNN
# -----------------------------
try:
    import torchvision
except Exception:
    torchvision = None


try:
    import torchvision
except Exception:
    torchvision = None

# -----------------------------
# PENet model import
# -----------------------------
try:
    from penet_core.model_depth import PENet_C2
except Exception:
    PENet_C2 = None


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def make_T(mat16) -> np.ndarray:
    T = np.array(mat16, dtype=np.float32).reshape(4, 4)
    return T


def apply_T(points_xyz: np.ndarray, T: np.ndarray) -> np.ndarray:
    """points_xyz: (N,3), T: (4,4) -> (N,3)"""
    if points_xyz.size == 0:
        return points_xyz
    ones = np.ones((points_xyz.shape[0], 1), dtype=np.float32)
    pts_h = np.hstack([points_xyz.astype(np.float32), ones])
    out = (T @ pts_h.T).T
    return out[:, 0:3]


def read_xyzi_from_cloud(msg: PointCloud2) -> np.ndarray:
    """Return (N,4) float32: x,y,z,intensity (intensity=0 if missing)."""
    fields = [f.name for f in msg.fields]
    has_intensity = "intensity" in fields
    pts = []
    if has_intensity:
        for p in point_cloud2.read_points(msg, field_names=("x", "y", "z", "intensity"), skip_nans=True):
            pts.append([p[0], p[1], p[2], p[3]])
    else:
        for p in point_cloud2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True):
            pts.append([p[0], p[1], p[2], 0.0])
    if len(pts) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32)


def create_cloud_xyz11(header: Header, arr: np.ndarray) -> PointCloud2:
    """
    arr: (N,11) float32
    [x,y,z,intensity,r,g,b,label,score0,score1,score2]
    """
    fields = [
        point_cloud2.PointField(name="x", offset=0, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="y", offset=4, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="z", offset=8, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="intensity", offset=12, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="r", offset=16, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="g", offset=20, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="b", offset=24, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="label", offset=28, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="score0", offset=32, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="score1", offset=36, datatype=point_cloud2.PointField.FLOAT32, count=1),
        point_cloud2.PointField(name="score2", offset=40, datatype=point_cloud2.PointField.FLOAT32, count=1),
    ]

    # pack points
    data = []
    for row in arr.astype(np.float32, copy=False):
        data.append(tuple(row.tolist()))
    return point_cloud2.create_cloud(header, fields, data)


def backproject_depth_to_cam_points(depth_m: np.ndarray, K: Intrinsics) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    depth_m: (H,W) meters, float32
    returns:
      pts_cam: (N,3) in camera frame
      uv: (N,2) int32 with columns [u, v]
      z: (N,) float32 (same as depth)
    """
    v_idx, u_idx = np.nonzero(depth_m > 0.0)
    if v_idx.size == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    z = depth_m[v_idx, u_idx].astype(np.float32)
    x = (u_idx.astype(np.float32) - K.cx) / K.fx * z
    y = (v_idx.astype(np.float32) - K.cy) / K.fy * z
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    uv = np.stack([u_idx.astype(np.int32), v_idx.astype(np.int32)], axis=1)
    return pts, uv, z


class PENetNode(Node):
    def __init__(self):
        super().__init__("penet_node")

        # -----------------------
        # Parameters
        # -----------------------
        self.declare_parameter("image_topic", "/kitti/image/color/left")
        self.declare_parameter("lidar_topic", "/kitti/point_cloud")

        self.declare_parameter("masked_image_topic", "/penet/masked_image")
        self.declare_parameter("score_map_topic", "/penet/score_map")
        self.declare_parameter("depth_topic", "/penet/depth_masked")
        self.declare_parameter("depth_points_cam_topic", "/penet/depth_points_cam")
        self.declare_parameter("depth_points_cam_segmented_topic", "/penet/depth_points_cam_segmented")
        self.declare_parameter("fused_points_topic", "/penet/fused_points")

        self.declare_parameter("cam_frame_id", "camera")
        self.declare_parameter("lidar_frame_id", "lidar")

        self.declare_parameter("checkpoint_path", "")
        self.declare_parameter("device", "cuda")  # "cuda" or "cpu"
        self.declare_parameter("network_model", "c2")  # must be c2

        self.declare_parameter("net_input_h", 352)
        self.declare_parameter("net_input_w", 1216)
        self.declare_parameter("resize_mode", "center_crop")  # center_crop | kitti_crop | top_left_crop | resize

        # intrinsics (for ORIGINAL image plane; we will adapt to processed image plane)
        self.declare_parameter("fx", 0.0)
        self.declare_parameter("fy", 0.0)
        self.declare_parameter("cx", 0.0)
        self.declare_parameter("cy", 0.0)

        # lidar->cam extrinsic (4x4 row-major)
        self.declare_parameter("T_lidar_to_cam", [1.0, 0.0, 0.0, 0.0,
                                                  0.0, 1.0, 0.0, 0.0,
                                                  0.0, 0.0, 1.0, 0.0,
                                                  0.0, 0.0, 0.0, 1.0])

        self.declare_parameter("maskrcnn_score_thresh", 0.5)
        self.declare_parameter("maskrcnn_mask_thresh", 0.8)
        self.declare_parameter("segmented_keep_thresh", 0.2)  # for depth_points_cam_segmented

        # score2: cyclist proxy: bicycle (2) + (optional) motorcycle (4)
        self.declare_parameter("score2_use_motorcycle", False)

        # Debug: projected sparse depth from LiDAR (in the processed image plane)
        self.declare_parameter("lidar_depth_topic", "/penet/lidar_depth")
        self.declare_parameter("lidar_depth_viz_topic", "/penet/lidar_depth_viz")
        self.declare_parameter("depth_viz_min_m", 0.5)
        self.declare_parameter("depth_viz_max_m", 40.0)

        self.declare_parameter("min_depth_m", 0.01)
        self.declare_parameter("max_depth_m", 70.5)

        self.declare_parameter("sync_slop_sec", 0.08)
        self.declare_parameter("sync_queue_size", 10)

        self.declare_parameter("allow_unsafe_checkpoint_load", True)

        # -----------------------
        # Load params
        # -----------------------
        self.image_topic = str(self.get_parameter("image_topic").value)
        self.lidar_topic = str(self.get_parameter("lidar_topic").value)
        self.cam_frame_id = str(self.get_parameter("cam_frame_id").value)
        self.lidar_frame_id = str(self.get_parameter("lidar_frame_id").value)

        fx = float(self.get_parameter("fx").value)
        fy = float(self.get_parameter("fy").value)
        cx = float(self.get_parameter("cx").value)
        cy = float(self.get_parameter("cy").value)
        self.K = Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy)

        self.T_lidar_to_cam = make_T(self.get_parameter("T_lidar_to_cam").value)
        self.T_cam_to_lidar = np.linalg.inv(self.T_lidar_to_cam).astype(np.float32)

        # -----------------------
        # ROS interfaces
        # -----------------------
        self.bridge = CvBridge()

        self.pub_masked_img = self.create_publisher(Image, self.get_parameter("masked_image_topic").value, 10)
        self.pub_score_map = self.create_publisher(Image, self.get_parameter("score_map_topic").value, 10)
        self.pub_depth = self.create_publisher(Image, self.get_parameter("depth_topic").value, 10)
        self.pub_lidar_depth = self.create_publisher(Image, self.get_parameter("lidar_depth_topic").value, 10)
        self.pub_lidar_depth_viz = self.create_publisher(Image, self.get_parameter("lidar_depth_viz_topic").value, 10)
        self.pub_depth_pc = self.create_publisher(PointCloud2, self.get_parameter("depth_points_cam_topic").value, 10)
        self.pub_depth_pc_seg = self.create_publisher(PointCloud2, self.get_parameter("depth_points_cam_segmented_topic").value, 10)
        self.pub_fused = self.create_publisher(PointCloud2, self.get_parameter("fused_points_topic").value, 10)

        # -----------------------
        # Models
        # -----------------------
        self.device = str(self.get_parameter("device").value)
        if torch is None:
            raise RuntimeError("PyTorch not available in this environment.")
        if self.device == "cuda" and not torch.cuda.is_available():
            self.get_logger().warn("CUDA requested but not available; falling back to CPU.")
            self.device = "cpu"
        self.device = torch.device(self.device)

        # Mask R-CNN
        self.seg_model = None
        if torchvision is not None:
            try:
                self.seg_model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights="DEFAULT")
                self.seg_model.to(self.device).eval()
            except Exception as e:
                self.get_logger().warn(f"Failed to init Mask R-CNN: {e}")
                self.seg_model = None

        # PENet
        self.penet = None
        self.weights_loaded = False
        if PENet_C2 is None:
            self.get_logger().error("Could not import PENet_C2 (penet_core.model_depth).")
        else:
            args = self._build_penet_args()
            self.penet = PENet_C2(args).to(self.device).eval()
            ckpt_path = str(self.get_parameter("checkpoint_path").value)
            allow_unsafe = bool(self.get_parameter("allow_unsafe_checkpoint_load").value)
            if ckpt_path:
                self.weights_loaded = self._load_checkpoint(ckpt_path, allow_unsafe)
            else:
                self.get_logger().error("checkpoint_path is empty; PENet weights not loaded.")

        # -----------------------
        # Subscribers with sync
        # -----------------------
        img_sub = message_filters.Subscriber(self, Image, self.image_topic)
        pc_sub = message_filters.Subscriber(self, PointCloud2, self.lidar_topic)

        slop = float(self.get_parameter("sync_slop_sec").value)
        sync_q = int(self.get_parameter("sync_queue_size").value)
        ats = message_filters.ApproximateTimeSynchronizer([img_sub, pc_sub], queue_size=sync_q, slop=slop)
        ats.registerCallback(self._callback)

        self.get_logger().info(
            f"Ready. Subscribing: image={self.image_topic}, lidar={self.lidar_topic}. "
            f"Publishing fused fields x,y,z,intensity,r,g,b,label,score0,score1,score2"
        )
        if not self.weights_loaded:
            self.get_logger().error("PENet weights not loaded; node will stay alive but will not process messages.")

    def center_crop_rgb(self, rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        h, w, _ = rgb.shape
        if out_h > h or out_w > w:
            raise ValueError(f"Cannot center-crop {h}x{w} to {out_h}x{out_w} (crop must be smaller).")
        y0 = (h - out_h) // 2
        x0 = (w - out_w) // 2
        return rgb[y0:y0 + out_h, x0:x0 + out_w, :]

    def _load_checkpoint(self, path: str, allow_unsafe: bool):
        """
        Loads checkpoint with weights_only=True + safe_globals allowlist.
        If that fails and allow_unsafe=True, loads with weights_only=False.
        """
        try:
            try:
                ckpt = torch.load(path, map_location=self.device, weights_only=True)
            except Exception as e:
                if allow_unsafe:
                    self.get_logger().warn(
                        f"weights_only=True failed ({e}); retrying with weights_only=False because allow_unsafe_checkpoint_load=True"
                    )
                    ckpt = torch.load(path, map_location=self.device, weights_only=False)
                else:
                    raise

            state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
            missing, unexpected = self.penet.load_state_dict(state, strict=False)
            self.get_logger().info(f"Loaded checkpoint '{path}'. missing={len(missing)} unexpected={len(unexpected)}")
            return True
        except Exception as e:
            self.get_logger().error(f"Failed to load checkpoint '{path}': {e}")
            return False

    def _build_penet_args(self):
        # Minimal args namespace to satisfy PENet_C2 in your penet_core
        class _Args(SimpleNamespace):
            pass

        args = _Args()
        # These names must exist (your earlier crash showed missing convolutional_layer_encoding)
        args.convolutional_layer_encoding = "xyz"
        args.network_model = "c2"
        args.dilation_rate = 2
        args.init_channels = 32
        args.feature_concat = True
        args.use_spp = True
        args.use_position = True
        args.device = str(self.device)
        return args

    def _run_maskrcnn(self, rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        rgb_u8: (H,W,3) uint8
        returns:
          union_mask: (H,W) uint8 {0,1}
          score_map: (H,W,3) float32 (score0..2)
          masked_rgb: (H,W,3) uint8
        """
        H, W, _ = rgb_u8.shape
        union = np.zeros((H, W), dtype=np.uint8)
        score_map = np.zeros((H, W, 3), dtype=np.float32)

        if self.seg_model is None:
            masked = rgb_u8.copy()
            return union, score_map, masked

        score_th = float(self.get_parameter("maskrcnn_score_thresh").value)
        mask_th = float(self.get_parameter("maskrcnn_mask_thresh").value)
        use_moto = bool(self.get_parameter("score2_use_motorcycle").value)
        cyclist_classes = (2, 4) if use_moto else (2,)

        # torchvision expects float tensor [0,1], CHW
        img_t = torch.from_numpy(rgb_u8).to(self.device).float() / 255.0
        img_t = img_t.permute(2, 0, 1)  # CHW

        out = self.seg_model([img_t])[0]
        scores = out.get("scores", None)
        labels = out.get("labels", None)
        masks = out.get("masks", None)

        if scores is None or labels is None or masks is None:
            masked = rgb_u8.copy()
            return union, score_map, masked

        scores_np = scores.detach().float().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        masks_np = masks.detach().float().cpu().numpy()  # (N,1,H,W)

        # COCO:
        # 1 person
        # 2 bicycle
        # 3 car
        # 4 motorcycle
        # 8 truck
        for i in range(len(scores_np)):
            if scores_np[i] < score_th:
                continue

            cls = int(labels_np[i])
            m = masks_np[i, 0]  # (H,W) float
            m_bin = (m >= mask_th).astype(np.uint8)
            m_score = (m * (m >= mask_th)).astype(np.float32)

            # union mask: person/car/truck/bicycle/(optional)motorcycle
            if cls in (1, 2, 3, 8) or (use_moto and cls == 4):
                union = np.maximum(union, m_bin)

            # score0: car+truck (3,8)
            # score1: person (1)
            # score2: cyclist proxy: bicycle (2) + optional motorcycle (4)
            if cls in (3, 8):
                score_map[..., 0] = np.maximum(score_map[..., 0], m_score)
            elif cls == 1:
                score_map[..., 1] = np.maximum(score_map[..., 1], m_score)
            elif cls in cyclist_classes:
                score_map[..., 2] = np.maximum(score_map[..., 2], m_score)

        masked = rgb_u8.copy()
        bg = (union == 0)
        masked[bg] = (masked[bg] * 0.15).astype(np.uint8)

        return union, score_map, masked

    def _publish_score_map(self, header: Header, score_map: np.ndarray):
        """
        score_map: (H,W,3) float32 -> sensor_msgs/Image encoding 32FC3
        """
        msg = Image()
        msg.header = header
        msg.height = int(score_map.shape[0])
        msg.width = int(score_map.shape[1])
        msg.encoding = "32FC3"
        msg.is_bigendian = False
        msg.step = int(msg.width * 3 * 4)
        msg.data = np.asarray(score_map, dtype=np.float32, order="C").tobytes()
        self.pub_score_map.publish(msg)

    def _publish_depth_raw(self, header: Header, depth_m: np.ndarray, pub: rclpy.publisher.Publisher):
        """
        depth_m: (H,W) float32 -> sensor_msgs/Image 32FC1 (raw meters)
        """
        msg = Image()
        msg.header = header
        msg.height = int(depth_m.shape[0])
        msg.width = int(depth_m.shape[1])
        msg.encoding = "32FC1"
        msg.is_bigendian = False
        msg.step = int(msg.width * 4)
        msg.data = np.asarray(depth_m, dtype=np.float32, order="C").tobytes()
        pub.publish(msg)

    def _publish_depth(self, header: Header, depth_m: np.ndarray):
        """
        Publish PENet masked depth on the configured depth_topic.
        """
        self._publish_depth_raw(header, depth_m, self.pub_depth)

    def _compute_processed_intrinsics(self, base: Intrinsics, orig_h: int, orig_w: int,
                                      out_h: int, out_w: int, resize_mode: str) -> Tuple[Intrinsics, int, int]:
        """
        Returns (K_use, crop_x0, crop_y0) where K_use matches the processed image that PENet sees.

        - center_crop: cx/cy are shifted by crop origin.
        - top_left_crop / kitti_crop: no shift.
        - resize: fx/fy/cx/cy are scaled.
        """
        crop_x0 = 0
        crop_y0 = 0

        if resize_mode == "center_crop":
            crop_y0 = (orig_h - out_h) // 2
            crop_x0 = (orig_w - out_w) // 2
            fx = base.fx
            fy = base.fy
            cx = base.cx - float(crop_x0)
            cy = base.cy - float(crop_y0)
            return Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy), crop_x0, crop_y0

        elif resize_mode in ("top_left_crop", "kitti_crop"):
            # Mimics the original zip's image[:352, :1216] cropping.
            fx = base.fx
            fy = base.fy
            cx = base.cx
            cy = base.cy
            return Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy), 0, 0

        elif resize_mode == "resize":
            sx = float(out_w) / float(orig_w)
            sy = float(out_h) / float(orig_h)
            fx = base.fx * sx
            fy = base.fy * sy
            cx = base.cx * sx
            cy = base.cy * sy
            return Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy), 0, 0

        raise RuntimeError(f"Unknown resize_mode: {resize_mode}")

    def _publish_depth_viz(self, header: Header, depth_m: np.ndarray, pub: rclpy.publisher.Publisher):
        """
        Publish an RGB visualization for a depth map (meters).
        Uses a fixed min/max to avoid 'flat gray' when RViz auto-scales poorly.
        """
        import cv2
        d = depth_m.astype(np.float32, copy=False)
        vmin = float(self.get_parameter("depth_viz_min_m").value)
        vmax = float(self.get_parameter("depth_viz_max_m").value)
        if vmax <= vmin:
            vmax = vmin + 1.0

        out = np.zeros_like(d, dtype=np.uint8)
        valid = d > 0.0
        if np.any(valid):
            dn = (np.clip(d[valid], vmin, vmax) - vmin) / (vmax - vmin)
            out[valid] = (dn * 255.0).astype(np.uint8)

        viz_bgr = cv2.applyColorMap(out, cv2.COLORMAP_JET)
        viz_rgb = cv2.cvtColor(viz_bgr, cv2.COLOR_BGR2RGB)

        msg = self.bridge.cv2_to_imgmsg(viz_rgb, encoding="rgb8")
        msg.header = header
        pub.publish(msg)

    def _callback(self, img_msg: Image, pc_msg: PointCloud2):
        if not self.weights_loaded:
            return

        if self.seg_model is None:
            return

        # ---- Decode image ----
        try:
            cv_img = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding="rgb8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge decode failed: {e}")
            return

        rgb_u8_full = np.asarray(cv_img, dtype=np.uint8)
        h0, w0, _ = rgb_u8_full.shape

        net_h = int(self.get_parameter("net_input_h").value)
        net_w = int(self.get_parameter("net_input_w").value)
        resize_mode = str(self.get_parameter("resize_mode").value)

        if resize_mode == "center_crop":
            rgb_u8 = self.center_crop_rgb(rgb_u8_full, net_h, net_w)
        elif resize_mode in ("top_left_crop", "kitti_crop"):
            # Mimics original zip behavior: image[:352, :1216]
            rgb_u8 = rgb_u8_full[0:net_h, 0:net_w, :]
        elif resize_mode == "resize":
            # If you prefer resize (may distort), use OpenCV:
            import cv2
            rgb_u8 = cv2.resize(rgb_u8_full, (net_w, net_h), interpolation=cv2.INTER_LINEAR)
        else:
            raise RuntimeError(f"Unknown resize_mode: {resize_mode}")

        H, W, _ = rgb_u8.shape

        # Intrinsics must match the processed image plane (crop/resize)
        K_use, crop_x0, crop_y0 = self._compute_processed_intrinsics(self.K, h0, w0, H, W, resize_mode)

        # ---- Run segmentation ----
        union_mask, score_map, masked_rgb = self._run_maskrcnn(rgb_u8)

        # Publish masked image + scores
        masked_msg = self.bridge.cv2_to_imgmsg(masked_rgb, encoding="rgb8")
        masked_msg.header = img_msg.header
        self.pub_masked_img.publish(masked_msg)
        self._publish_score_map(img_msg.header, score_map)

        # ---- Read LiDAR ----
        try:
            lidar_xyzi = read_xyzi_from_cloud(pc_msg)  # (N,4)
        except Exception as e:
            self.get_logger().error(f"PointCloud2 parse failed: {e}")
            return

        # Scale intensity like your zip
        lidar_xyzi = lidar_xyzi.astype(np.float32, copy=False)
        lidar_xyzi[:, 3] *= 10.0

        # ---- Build sparse depth in camera image plane ----
        pts_lidar = lidar_xyzi[:, 0:3]
        pts_cam = apply_T(pts_lidar, self.T_lidar_to_cam)  # lidar->cam
        X, Y, Z = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]

        valid = Z > 0.1
        X, Y, Z = X[valid], Y[valid], Z[valid]

        u = (X * K_use.fx / Z + K_use.cx).astype(np.int32)
        v = (Y * K_use.fy / Z + K_use.cy).astype(np.int32)
        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u = u[in_img]
        v = v[in_img]
        z = Z[in_img].astype(np.float32)

        sparse_depth = np.zeros((H, W), dtype=np.float32)
        for ui, vi, zi in zip(u, v, z):
            cur = sparse_depth[vi, ui]
            if cur == 0.0 or zi < cur:
                sparse_depth[vi, ui] = zi

        # Publish projected sparse depth from LiDAR for calibration debugging
        self._publish_depth_raw(img_msg.header, sparse_depth, self.pub_lidar_depth)
        self._publish_depth_viz(img_msg.header, sparse_depth, self.pub_lidar_depth_viz)

        # ---- Run PENet depth completion ----
        rgb_t = torch.from_numpy(rgb_u8).to(self.device).float() / 255.0
        rgb_t = rgb_t.permute(2, 0, 1).unsqueeze(0)  # 1x3xHxW

        d_t = torch.from_numpy(sparse_depth).to(self.device).float().unsqueeze(0).unsqueeze(0)  # 1x1xHxW

        if K_use.fx <= 0.0 or K_use.fy <= 0.0:
            self.get_logger().error("Invalid intrinsics (fx/fy <= 0).")
            return

        vv, uu = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
        pos_x = (uu - K_use.cx) / K_use.fx * sparse_depth
        pos_y = (vv - K_use.cy) / K_use.fy * sparse_depth
        pos_z = sparse_depth
        pos = np.stack([pos_x, pos_y, pos_z], axis=0)  # 3xHxW
        pos_t = torch.from_numpy(pos).to(self.device).float().unsqueeze(0)  # 1x3xHxW

        K_t = torch.tensor([[K_use.fx, 0.0, K_use.cx],
                            [0.0, K_use.fy, K_use.cy],
                            [0.0, 0.0, 1.0]], device=self.device, dtype=torch.float32).unsqueeze(0)

        batch = {
            "rgb": rgb_t,
            "d": d_t,
            "position": pos_t,
            "K": K_t,
        }

        with torch.no_grad():
            out = self.penet(batch)

        pred = out[-1] if isinstance(out, (tuple, list)) else out
        pred = pred.squeeze().detach().float().cpu().numpy()  # (H,W)

        # ---- Depth range clamp like zip ----
        min_d = float(self.get_parameter("min_depth_m").value)
        max_d = float(self.get_parameter("max_depth_m").value)
        pred[(pred < min_d) | (pred > max_d)] = 0.0

        # Apply segmentation union mask (keep only targets)
        depth_masked = pred.copy()
        depth_masked[union_mask == 0] = 0.0

        # Publish masked depth
        self._publish_depth(img_msg.header, depth_masked)

        # ---- Backproject to camera cloud ----
        pts_cam_pred, uv, _ = backproject_depth_to_cam_points(depth_masked, K_use)
        if pts_cam_pred.shape[0] == 0:
            return

        u_pix = uv[:, 0]
        v_pix = uv[:, 1]

        # rgb-ish like zip: image/3
        rgb_f = (rgb_u8[v_pix, u_pix, :].astype(np.float32) / 3.0)  # (N,3)
        scores = score_map[v_pix, u_pix, :].astype(np.float32)      # (N,3)

        # Camera cloud arr (N,11)
        Np = pts_cam_pred.shape[0]
        cam_arr = np.zeros((Np, 11), dtype=np.float32)
        cam_arr[:, 0:3] = pts_cam_pred
        cam_arr[:, 3] = 0.0
        cam_arr[:, 4:7] = rgb_f
        cam_arr[:, 7] = 1.0  # pseudo label
        cam_arr[:, 8:11] = scores

        cam_header = Header()
        cam_header.stamp = img_msg.header.stamp
        cam_header.frame_id = self.cam_frame_id
        self.pub_depth_pc.publish(create_cloud_xyz11(cam_header, cam_arr))

        # segmented camera cloud
        keep_th = float(self.get_parameter("segmented_keep_thresh").value)
        keep = (np.max(scores, axis=1) >= keep_th)
        cam_arr_seg = cam_arr[keep]
        self.pub_depth_pc_seg.publish(create_cloud_xyz11(cam_header, cam_arr_seg))

        # ---- Fused cloud in LiDAR frame ----
        Nl = lidar_xyzi.shape[0]
        lidar_arr = np.zeros((Nl, 11), dtype=np.float32)
        lidar_arr[:, 0:3] = lidar_xyzi[:, 0:3]
        lidar_arr[:, 3] = lidar_xyzi[:, 3]
        lidar_arr[:, 4:7] = 0.0
        lidar_arr[:, 7] = 2.0
        lidar_arr[:, 8:11] = 0.0  # zip behavior: scores are zeros for real lidar

        # Pseudo points cam->lidar
        pts_lidar_pred = apply_T(pts_cam_pred, self.T_cam_to_lidar)
        pseudo_arr = np.zeros((Np, 11), dtype=np.float32)
        pseudo_arr[:, 0:3] = pts_lidar_pred
        pseudo_arr[:, 3] = 0.0
        pseudo_arr[:, 4:7] = rgb_f
        pseudo_arr[:, 7] = 1.0
        pseudo_arr[:, 8:11] = scores

        fused = np.concatenate([lidar_arr, pseudo_arr], axis=0)

        fused_header = Header()
        fused_header.stamp = img_msg.header.stamp
        fused_header.frame_id = self.lidar_frame_id
        self.pub_fused.publish(create_cloud_xyz11(fused_header, fused))


def main(args=None):
    rclpy.init(args=args)
    node = PENetNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
