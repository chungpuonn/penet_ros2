#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import types
import argparse
from types import SimpleNamespace
from dataclasses import dataclass
from typing import Tuple

import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, PointCloud2, PointField
from std_msgs.msg import Header

from cv_bridge import CvBridge
import message_filters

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

# -----------------------------
# PENet model import
# -----------------------------
try:
    from penet_core.model_depth import PENet_C2
except Exception:
    PENet_C2 = None


# -----------------------------
# PointCloud2 helpers
# -----------------------------
FIELDS_11 = [
    ("x", PointField.FLOAT32, 1),
    ("y", PointField.FLOAT32, 1),
    ("z", PointField.FLOAT32, 1),
    ("intensity", PointField.FLOAT32, 1),
    ("r", PointField.FLOAT32, 1),
    ("g", PointField.FLOAT32, 1),
    ("b", PointField.FLOAT32, 1),
    ("label", PointField.FLOAT32, 1),
    ("score0", PointField.FLOAT32, 1),
    ("score1", PointField.FLOAT32, 1),
    ("score2", PointField.FLOAT32, 1),
]


def make_fields_11():
    fields = []
    offset = 0
    for name, datatype, count in FIELDS_11:
        fields.append(PointField(name=name, offset=offset, datatype=datatype, count=count))
        offset += 4 * count
    return fields, offset  # fields, point_step


def create_cloud_xyz11(header: Header, arr: np.ndarray) -> PointCloud2:
    assert arr.ndim == 2 and arr.shape[1] == 11
    arr = np.asarray(arr, dtype=np.float32, order="C")
    fields, point_step = make_fields_11()
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(arr.shape[0])
    msg.fields = fields
    msg.is_bigendian = False
    msg.point_step = point_step
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = False
    msg.data = arr.tobytes()
    return msg


def read_xyzi_from_cloud(msg: PointCloud2) -> np.ndarray:
    offsets = {f.name: f.offset for f in msg.fields}
    if "x" not in offsets or "y" not in offsets or "z" not in offsets:
        raise RuntimeError("PointCloud2 missing x/y/z fields")

    has_i = "intensity" in offsets
    point_step = msg.point_step
    data = msg.data
    n = msg.width * msg.height

    buf = np.frombuffer(data, dtype=np.uint8).reshape((n, point_step))

    def get_f32(col_off: int) -> np.ndarray:
        return buf[:, col_off:col_off + 4].view(np.float32).reshape(-1)

    x = get_f32(offsets["x"])
    y = get_f32(offsets["y"])
    z = get_f32(offsets["z"])
    i = get_f32(offsets["intensity"]) if has_i else np.zeros_like(x, dtype=np.float32)
    return np.stack([x, y, z, i], axis=1).astype(np.float32, copy=False)


# -----------------------------
# Intrinsics and transforms
# -----------------------------
@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def adjust_K_for_center_crop(K: Intrinsics, src_w: int, src_h: int, dst_w: int, dst_h: int) -> Tuple[Intrinsics, int, int]:
    """
    Center-crop from (src_w,src_h) -> (dst_w,dst_h).
    Returns: (K_eff, x0, y0) where crop ROI is [x0:x0+dst_w, y0:y0+dst_h]
    """
    x0 = max(0, (src_w - dst_w) // 2)
    y0 = max(0, (src_h - dst_h) // 2)
    K_eff = Intrinsics(
        fx=K.fx,
        fy=K.fy,
        cx=K.cx - float(x0),
        cy=K.cy - float(y0),
    )
    return K_eff, x0, y0


def adjust_K_for_resize(K: Intrinsics, src_w: int, src_h: int, dst_w: int, dst_h: int) -> Intrinsics:
    sx = float(dst_w) / float(src_w)
    sy = float(dst_h) / float(src_h)
    return Intrinsics(
        fx=K.fx * sx,
        fy=K.fy * sy,
        cx=K.cx * sx,
        cy=K.cy * sy,
    )


def backproject_depth_to_cam_points(depth_m: np.ndarray, K: Intrinsics):
    assert depth_m.ndim == 2
    v_idx, u_idx = np.nonzero(depth_m > 0.0)
    z = depth_m[v_idx, u_idx].astype(np.float32)
    u = u_idx.astype(np.float32)
    v = v_idx.astype(np.float32)
    x = (u - K.cx) * z / K.fx
    y = (v - K.cy) * z / K.fy
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    uv = np.stack([u_idx, v_idx], axis=1).astype(np.int32)
    return pts, uv, z


def apply_T(pts_xyz: np.ndarray, T: np.ndarray) -> np.ndarray:
    n = pts_xyz.shape[0]
    homo = np.ones((n, 4), dtype=np.float32)
    homo[:, 0:3] = pts_xyz
    out = (T @ homo.T).T
    return out[:, 0:3].astype(np.float32)


# -----------------------------
# Padding helpers (bottom/right only)
# -----------------------------
def pad_bottom_right(arr: np.ndarray, pad_h: int, pad_w: int, value=0):
    if pad_h == 0 and pad_w == 0:
        return arr
    if arr.ndim == 2:
        return np.pad(arr, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=value)
    if arr.ndim == 3:
        return np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=value)
    raise ValueError(f"Unsupported ndim for padding: {arr.ndim}")


class PENetNode(Node):
    def __init__(self):
        super().__init__("penet_node")

        # ---- Parameters ----
        self.declare_parameter("image_topic", "/kitti/image/color/left")
        self.declare_parameter("lidar_topic", "/kitti/point_cloud")

        self.declare_parameter("masked_image_topic", "/penet/masked_image")
        self.declare_parameter("score_map_topic", "/penet/score_map")
        self.declare_parameter("depth_topic", "/penet/depth_masked")
        self.declare_parameter("depth_points_cam_topic", "/penet/depth_points_cam")
        self.declare_parameter("depth_points_cam_segmented_topic", "/penet/depth_points_cam_segmented")
        self.declare_parameter("fused_points_topic", "/penet/fused_points")
        self.declare_parameter("lidar_depth_topic", "/penet/lidar_depth")

        self.declare_parameter("cam_frame_id", "camera")
        self.declare_parameter("lidar_frame_id", "lidar")

        self.declare_parameter("checkpoint_path", "")
        self.declare_parameter("device", "cuda")
        self.declare_parameter("network_model", "c2")

        self.declare_parameter("net_input_h", 352)
        self.declare_parameter("net_input_w", 1216)
        self.declare_parameter("resize_mode", "center_crop")  # center_crop | resize

        # score2: cyclist proxy: bicycle (2) + (optional) motorcycle (4)
        self.declare_parameter("score2_use_motorcycle", False)

        # PENet output interpretation (helps fix “pyramid/frustum” clouds if output isn't meters)
        # meters: use pred as-is
        # normalized: pred in [0..1], scaled by max_depth_m
        # inverse: pred is inverse depth (1/z)
        self.declare_parameter("depth_pred_mode", "meters")   # meters|normalized|inverse
        self.declare_parameter("depth_pred_scale", 1.0)       # extra multiplier after mode conversion

        # Make input sizes robust to PENet down/up-sampling blocks
        self.declare_parameter("enable_pad_to_multiple", True)
        self.declare_parameter("pad_multiple", 32)  # 32 is safe for most PENet forks

        # intrinsics
        self.declare_parameter("fx", 0.0)
        self.declare_parameter("fy", 0.0)
        self.declare_parameter("cx", 0.0)
        self.declare_parameter("cy", 0.0)

        # extrinsics: T_lidar_to_cam (row-major 16 floats)
        self.declare_parameter("T_lidar_to_cam", [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0
        ])

        # segmentation thresholds
        self.declare_parameter("maskrcnn_score_thresh", 0.5)
        self.declare_parameter("maskrcnn_mask_thresh", 0.8)
        self.declare_parameter("segmented_keep_thresh", 0.2)

        # depth filtering
        self.declare_parameter("min_depth_m", 0.01)
        self.declare_parameter("max_depth_m", 70.5)

        # time sync
        self.declare_parameter("sync_slop_sec", 0.08)
        self.declare_parameter("sync_queue_size", 10)

        self.declare_parameter("allow_unsafe_checkpoint_load", True)

        self.image_topic = self.get_parameter("image_topic").value
        self.lidar_topic = self.get_parameter("lidar_topic").value

        self.K = Intrinsics(
            fx=float(self.get_parameter("fx").value),
            fy=float(self.get_parameter("fy").value),
            cx=float(self.get_parameter("cx").value),
            cy=float(self.get_parameter("cy").value),
        )
        if self.K.fx <= 0 or self.K.fy <= 0:
            self.get_logger().warn("fx/fy not set (<=0). Projection/backprojection will be invalid until intrinsics are correct.")

        T_list = self.get_parameter("T_lidar_to_cam").value
        
        if len(T_list) != 16:
            raise RuntimeError("T_lidar_to_cam must be 16 floats row-major")
        self.T_lidar_to_cam = np.array(T_list, dtype=np.float32).reshape(4, 4)
        # print(self.T_lidar_to_cam)
        self.T_cam_to_lidar = np.linalg.inv(self.T_lidar_to_cam).astype(np.float32)

        self.cam_frame_id = self.get_parameter("cam_frame_id").value
        self.lidar_frame_id = self.get_parameter("lidar_frame_id").value

        net_model = str(self.get_parameter("network_model").value).lower().strip()
        if net_model != "c2":
            raise RuntimeError(f"Unsupported network_model='{net_model}'. Use 'c2'.")

        # ---- Device ----
        dev_param = str(self.get_parameter("device").value).lower()
        if dev_param == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda:0")
        else:
            self.device = torch.device("cpu")

        self.bridge = CvBridge()

        # ---- Load PENet ----
        if PENet_C2 is None:
            raise RuntimeError("Cannot import PENet_C2. Check penet_core/model_depth.py is present and importable.")

        # Keep args minimal but include what your fork needs
        args = SimpleNamespace(
            convolutional_layer_encoding="xyz",
            dilation_rate=2,
            network_model=net_model
        )

        self.penet = PENet_C2(args).to(self.device).eval()

        self.weights_loaded = False
        ckpt_path = str(self.get_parameter("checkpoint_path").value)
        allow_unsafe = bool(self.get_parameter("allow_unsafe_checkpoint_load").value)

        if ckpt_path == "":
            self.get_logger().error("checkpoint_path is empty. Node will not process messages.")
        else:
            self._load_checkpoint(ckpt_path, allow_unsafe)

        # ---- Load Mask R-CNN ----
        self.seg_model = None
        if torchvision is None:
            self.get_logger().error("torchvision not available; cannot run Mask R-CNN.")
        else:
            self.seg_model = self._build_maskrcnn().to(self.device).eval()

        # ---- Publishers ----
        self.pub_masked_img = self.create_publisher(Image, self.get_parameter("masked_image_topic").value, 10)
        self.pub_score_map = self.create_publisher(Image, self.get_parameter("score_map_topic").value, 10)
        self.pub_depth = self.create_publisher(Image, self.get_parameter("depth_topic").value, 10)
        self.pub_depth_pc = self.create_publisher(PointCloud2, self.get_parameter("depth_points_cam_topic").value, 10)
        self.pub_depth_pc_seg = self.create_publisher(PointCloud2, self.get_parameter("depth_points_cam_segmented_topic").value, 10)
        self.pub_fused = self.create_publisher(PointCloud2, self.get_parameter("fused_points_topic").value, 10)
        self.pub_lidar_depth = self.create_publisher(Image, self.get_parameter("lidar_depth_topic").value, 10)
        
        # ---- Subscribers (sync) ----
        sync_q = int(self.get_parameter("sync_queue_size").value)
        slop = float(self.get_parameter("sync_slop_sec").value)

        img_sub = message_filters.Subscriber(self, Image, self.image_topic)
        pc_sub = message_filters.Subscriber(self, PointCloud2, self.lidar_topic)
        ats = message_filters.ApproximateTimeSynchronizer([img_sub, pc_sub], queue_size=sync_q, slop=slop)
        ats.registerCallback(self._callback)

        self.get_logger().info(
            f"Ready. Subscribing: image={self.image_topic}, lidar={self.lidar_topic}. "
            f"Publishing fused fields x,y,z,intensity,r,g,b,label,score0,score1,score2"
        )
        if not self.weights_loaded:
            self.get_logger().error("PENet weights not loaded; node will stay alive but will not process messages.")

    def center_crop_rgb(self, rgb: np.ndarray, out_h: int, out_w: int) -> Tuple[np.ndarray, int, int]:
        h, w, _ = rgb.shape
        if out_h > h or out_w > w:
            raise ValueError(f"Cannot center-crop {h}x{w} to {out_h}x{out_w}.")
        y0 = (h - out_h) // 2
        x0 = (w - out_w) // 2
        return rgb[y0:y0+out_h, x0:x0+out_w, :], y0, x0

    def _load_checkpoint(self, path: str, allow_unsafe: bool):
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
            self.weights_loaded = True

        except Exception as e:
            self.get_logger().error(f"Failed to load checkpoint '{path}': {e}")
            self.weights_loaded = False

    def _build_maskrcnn(self):
        try:
            from torchvision.models.detection import maskrcnn_resnet50_fpn
            from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
            weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
            return maskrcnn_resnet50_fpn(weights=weights)
        except Exception:
            return torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)

    @torch.no_grad()
    def _run_maskrcnn(self, rgb_u8: np.ndarray):
        H, W, _ = rgb_u8.shape
        union = np.zeros((H, W), dtype=np.uint8)
        score_map = np.zeros((H, W, 3), dtype=np.float32)

        if self.seg_model is None:
            return union, score_map, rgb_u8.copy()

        score_th = float(self.get_parameter("maskrcnn_score_thresh").value)
        mask_th = float(self.get_parameter("maskrcnn_mask_thresh").value)
        use_moto = bool(self.get_parameter("score2_use_motorcycle").value)

        img_t = torch.from_numpy(rgb_u8).to(self.device).float() / 255.0
        img_t = img_t.permute(2, 0, 1)

        out = self.seg_model([img_t])[0]
        scores = out.get("scores", None)
        labels = out.get("labels", None)
        masks = out.get("masks", None)
        if scores is None or labels is None or masks is None:
            return union, score_map, rgb_u8.copy()

        scores_np = scores.detach().float().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        masks_np = masks.detach().float().cpu().numpy()  # (N,1,H,W)

        for i in range(masks_np.shape[0]):
            if scores_np[i] < score_th:
                continue
            cls = int(labels_np[i])
            m = masks_np[i, 0]
            m_bin = (m >= mask_th).astype(np.uint8)
            m_score = (m * (m >= mask_th)).astype(np.float32)

            # Union mask for "targets" (car/ped/cyclist proxy)
            # Union mask (targets) — include motorcycle only if enabled
            if cls in (1, 3, 8) or (use_moto and cls == 2) or (use_moto and cls == 4):
                union = np.maximum(union, m_bin)

            if cls in (3, 8):
                score_map[..., 0] = np.maximum(score_map[..., 0], m_score)
            elif cls == 1:
                score_map[..., 1] = np.maximum(score_map[..., 1], m_score)
                
            # score2: cyclist proxy — bicycle always, motorcycle optional
            if (use_moto and cls == 2) or (use_moto and cls == 4):
                score_map[..., 2] = np.maximum(score_map[..., 2], m_score)

        masked = rgb_u8.copy()
        bg = (union == 0)
        masked[bg] = (masked[bg] * 0.15).astype(np.uint8)
        return union, score_map, masked

    def _publish_score_map(self, header: Header, score_map: np.ndarray):
        msg = Image()
        msg.header = header
        msg.height = int(score_map.shape[0])
        msg.width = int(score_map.shape[1])
        msg.encoding = "32FC3"
        msg.is_bigendian = False
        msg.step = int(msg.width * 3 * 4)
        msg.data = np.asarray(score_map, dtype=np.float32, order="C").tobytes()
        self.pub_score_map.publish(msg)

    def _publish_depth(self, header: Header, depth_m: np.ndarray):
        msg = Image()
        msg.header = header
        msg.height = int(depth_m.shape[0])
        msg.width = int(depth_m.shape[1])
        msg.encoding = "32FC1"
        msg.is_bigendian = False
        msg.step = int(msg.width * 4)
        msg.data = np.asarray(depth_m, dtype=np.float32, order="C").tobytes()
        self.pub_depth.publish(msg)

    def _publish_depth_on(self, pub, header: Header, depth_m: np.ndarray):
        msg = Image()
        msg.header = header
        msg.height = int(depth_m.shape[0])
        msg.width = int(depth_m.shape[1])
        msg.encoding = "32FC1"
        msg.is_bigendian = False
        msg.step = int(msg.width * 4)
        msg.data = np.asarray(depth_m, dtype=np.float32, order="C").tobytes()
        pub.publish(msg)

    def _callback(self, img_msg: Image, pc_msg: PointCloud2):
        if not self.weights_loaded or self.seg_model is None:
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

        # ---- Crop/resize and compute adjusted intrinsics K_adj ----
        if resize_mode == "center_crop":
            rgb_u8, y0, x0 = self.center_crop_rgb(rgb_u8_full, net_h, net_w)
            K_adj = Intrinsics(
                fx=self.K.fx,
                fy=self.K.fy,
                cx=self.K.cx - float(x0),
                cy=self.K.cy - float(y0),
            )
        elif resize_mode == "resize":
            import cv2
            rgb_u8 = cv2.resize(rgb_u8_full, (net_w, net_h), interpolation=cv2.INTER_LINEAR)
            sx = float(net_w) / float(w0)
            sy = float(net_h) / float(h0)
            K_adj = Intrinsics(
                fx=self.K.fx * sx,
                fy=self.K.fy * sy,
                cx=self.K.cx * sx,
                cy=self.K.cy * sy,
            )
        else:
            self.get_logger().error(f"Unknown resize_mode: {resize_mode}")
            return

        H, W, _ = rgb_u8.shape

        if K_adj.fx <= 0.0 or K_adj.fy <= 0.0:
            self.get_logger().error("Invalid intrinsics (fx/fy <= 0). Cannot proceed.")
            return

        # ---- Run segmentation on processed image ----
        union_mask, score_map, masked_rgb = self._run_maskrcnn(rgb_u8)

        # Publish masked image + scores (these match the processed size)
        masked_msg = self.bridge.cv2_to_imgmsg(masked_rgb, encoding="rgb8")
        masked_msg.header = img_msg.header
        self.pub_masked_img.publish(masked_msg)
        self._publish_score_map(img_msg.header, score_map)

        # ---- Read LiDAR ----
        try:
            lidar_xyzi = read_xyzi_from_cloud(pc_msg)
        except Exception as e:
            self.get_logger().error(f"PointCloud2 parse failed: {e}")
            return

        lidar_xyzi = lidar_xyzi.astype(np.float32, copy=False)
        lidar_xyzi[:, 3] *= 10.0

        # ---- Project LiDAR to sparse depth using K_adj and processed image size ----
        pts_lidar = lidar_xyzi[:, 0:3]
        pts_cam = apply_T(pts_lidar, self.T_lidar_to_cam)

        Xc, Yc, Zc = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
        valid = Zc > 0.1
        Xc, Yc, Zc = Xc[valid], Yc[valid], Zc[valid]

        u = (Xc * K_adj.fx / Zc + K_adj.cx).astype(np.int32)
        v = (Yc * K_adj.fy / Zc + K_adj.cy).astype(np.int32)

        in_img = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u = u[in_img]
        v = v[in_img]
        z = Zc[in_img].astype(np.float32)

        sparse_depth = np.zeros((H, W), dtype=np.float32)
        for ui, vi, zi in zip(u, v, z):
            cur = sparse_depth[vi, ui]
            if cur == 0.0 or zi < cur:
                sparse_depth[vi, ui] = zi

        # Debug: publish LiDAR-projected sparse depth (in meters, 32FC1)
        self._publish_depth_on(self.pub_lidar_depth, img_msg.header, sparse_depth)

        # ---- Optional pad to multiple (bottom/right) to avoid off-by-1 cat errors ----
        enable_pad = bool(self.get_parameter("enable_pad_to_multiple").value)
        mult = int(self.get_parameter("pad_multiple").value)
        if enable_pad and mult > 1:
            pad_h = (mult - (H % mult)) % mult
            pad_w = (mult - (W % mult)) % mult
        else:
            pad_h = 0
            pad_w = 0

        rgb_u8_pad = pad_bottom_right(rgb_u8, pad_h, pad_w, value=0)
        union_pad = pad_bottom_right(union_mask, pad_h, pad_w, value=0)
        score_pad = pad_bottom_right(score_map, pad_h, pad_w, value=0.0)
        depth_pad = pad_bottom_right(sparse_depth, pad_h, pad_w, value=0.0)

        Hp, Wp, _ = rgb_u8_pad.shape

        # ---- Build tensors for PENet ----
        rgb_t = torch.from_numpy(rgb_u8_pad).to(self.device).float() / 255.0
        rgb_t = rgb_t.permute(2, 0, 1).unsqueeze(0)  # 1x3xHp xWp

        d_t = torch.from_numpy(depth_pad).to(self.device).float().unsqueeze(0).unsqueeze(0)  # 1x1xHp xWp

        # position encoding for xyz
        u_grid = np.tile(np.arange(Wp, dtype=np.float32)[None, :], (Hp, 1))
        v_grid = np.tile(np.arange(Hp, dtype=np.float32)[:, None], (1, Wp))
        d = depth_pad.astype(np.float32)

        X = (u_grid - K_adj.cx) * d / float(K_adj.fx)
        Y = (v_grid - K_adj.cy) * d / float(K_adj.fy)
        Z = d
        pos = np.stack([X, Y, Z], axis=0).astype(np.float32)   # 3xHp xWp
        pos_t = torch.from_numpy(pos).to(self.device).unsqueeze(0)  # 1x3xHp xWp

        K_np = np.array([
            [K_adj.fx, 0.0,    K_adj.cx],
            [0.0,    K_adj.fy, K_adj.cy],
            [0.0,     0.0,     1.0],
        ], dtype=np.float32)
        K_t = torch.from_numpy(K_np).to(self.device).unsqueeze(0)  # 1x3x3

        batch = {"rgb": rgb_t, "d": d_t, "position": pos_t, "K": K_t}

        with torch.no_grad():
            out = self.penet(batch)

        pred = out[-1] if isinstance(out, (tuple, list)) else out
        pred = pred.squeeze().detach().float().cpu().numpy()  # Hp xWp

        # Unpad back to processed size HxW
        pred = pred[:H, :W]

        # ---- Convert PENet output to metric depth if needed ----
        mode = str(self.get_parameter("depth_pred_mode").value).lower().strip()
        scale = float(self.get_parameter("depth_pred_scale").value)
        max_d_cfg = float(self.get_parameter("max_depth_m").value)

        if mode == "normalized":
            pred = pred * max_d_cfg
        elif mode == "inverse":
            pred = 1.0 / np.clip(pred, 1e-6, None)
        elif mode == "meters":
            pass
        else:
            self.get_logger().warn(f"Unknown depth_pred_mode='{mode}', treating as 'meters'")
        pred = pred * scale

        # ---- Depth range clamp ----
        min_d = float(self.get_parameter("min_depth_m").value)
        max_d = max_d_cfg
        pred[(pred < min_d) | (pred > max_d)] = 0.0

        # ---- Mask to targets (use unpadded union_mask) ----
        depth_masked = pred * union_mask.astype(np.float32)

        # Publish depth
        self._publish_depth(img_msg.header, depth_masked)

        # ---- Backproject to camera cloud ----
        pts_cam_pred, uv, _ = backproject_depth_to_cam_points(depth_masked, K_adj)
        if pts_cam_pred.shape[0] == 0:
            return

        u_pix = uv[:, 0]
        v_pix = uv[:, 1]

        rgb_f = (rgb_u8[v_pix, u_pix, :].astype(np.float32) / 3.0)
        scores = score_map[v_pix, u_pix, :].astype(np.float32)

        Np = pts_cam_pred.shape[0]
        cam_arr = np.zeros((Np, 11), dtype=np.float32)
        cam_arr[:, 0:3] = pts_cam_pred
        cam_arr[:, 3] = 0.0
        cam_arr[:, 4:7] = rgb_f
        cam_arr[:, 7] = 1.0
        cam_arr[:, 8:11] = scores

        cam_header = Header()
        cam_header.stamp = img_msg.header.stamp
        cam_header.frame_id = self.cam_frame_id
        self.pub_depth_pc.publish(create_cloud_xyz11(cam_header, cam_arr))

        keep_th = float(self.get_parameter("segmented_keep_thresh").value)
        keep = (np.max(scores, axis=1) >= keep_th)
        cam_arr_seg = cam_arr[keep]
        self.pub_depth_pc_seg.publish(create_cloud_xyz11(cam_header, cam_arr_seg))

        # ---- Fused cloud in LiDAR frame ----
        Nl = lidar_xyzi.shape[0]
        lidar_arr = np.zeros((Nl, 11), dtype=np.float32)
        lidar_arr[:, 0:3] = lidar_xyzi[:, 0:3]
        lidar_arr[:, 3] = lidar_xyzi[:, 3]
        lidar_arr[:, 7] = 2.0  # label
        # rgb + scores remain zeros for real LiDAR

        pts_lidar_pred = apply_T(pts_cam_pred, self.T_cam_to_lidar)
        pseudo_arr = np.zeros((Np, 11), dtype=np.float32)
        pseudo_arr[:, 0:3] = pts_lidar_pred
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
