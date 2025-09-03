# For licensing see accompanying LICENSE file.
# Copyright (C) 2025 Apple Inc. All Rights Reserved.

"""
可视化世界坐标系下的点云

处理完整数据集并进行可视化。
实现世界坐标系下（xyz为右下前）的点云处理和显示。

特点：
- 使用 viser 进行实时3D可视化
- 一次性处理全部帧数据
- 世界坐标系下的点云投影
- 支持帧间隔采样以优化性能
- 处理RGB图像与深度图尺寸不一致问题
- 简洁的可视化界面

使用方法：
python tools/visualize.py dataset_path --port 8080 --frame-interval 1
"""

from itertools import count
import os
import argparse
import logging
import time
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
from PIL import Image
import torch
import viser
from scipy.spatial.transform import Rotation

from cubifyanything.dataset import CubifyAnythingDataset
from cubifyanything.capture_stream import CaptureDataset


def setup_logging():
    """设置日志配置"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('visualize.log')
        ]
    )
    return logging.getLogger(__name__)


def get_camera_coords(depth):
    """获取相机坐标"""
    height, width = depth.shape
    device = depth.device

    # camera xy.
    camera_coords = torch.stack(
        torch.meshgrid(
            torch.arange(0, width, device=device),
            torch.arange(0, height, device=device), indexing='xy'),
        dim=-1)

    return camera_coords


def unproject_to_world(depth, K, RT, T_gravity=None, max_depth=10.0):
    """
    将深度图投影到世界坐标系下的点云

    Args:
        depth: 深度图 (H, W)
        K: 相机内参矩阵 (3, 3)
        RT: 相机到传感器的4x4位姿矩阵
        T_gravity: 相机相对于重力方向的3x3旋转矩阵，可选
        max_depth: 最大深度阈值

    Returns:
        world_xyz: 世界坐标系下的3D点 (H, W, 3)
        valid: 有效点的掩码 (H, W)
    """
    camera_coords = get_camera_coords(depth) * depth[..., None]

    intrinsics_4x4 = torch.eye(4, device=depth.device)
    intrinsics_4x4[:3, :3] = K

    valid = depth > 0
    if max_depth is not None:
        valid &= (depth < max_depth)

    depth_expanded = depth[..., None]
    uvd = torch.cat((camera_coords, depth_expanded, torch.ones_like(depth_expanded)), dim=-1)

    # 从像素坐标转换到相机坐标系
    camera_xyz = torch.linalg.inv(intrinsics_4x4) @ uvd.view(-1, 4).T

    # 转换到世界坐标系
    # 如果有重力对齐矩阵，先应用它
    if T_gravity is not None:
        # 扩展T_gravity到4x4矩阵
        T_gravity_4x4 = torch.eye(4, device=depth.device)
        T_gravity_4x4[:3, :3] = T_gravity
        camera_xyz = T_gravity_4x4 @ camera_xyz

    # 应用传感器位姿变换
    world_xyz = RT @ camera_xyz

    return world_xyz.T[..., :-1].reshape(uvd.shape[0], uvd.shape[1], 3), valid


def resize_image_to_depth(image_rgb: np.ndarray, depth_shape: tuple) -> np.ndarray:
    """
    调整RGB图像尺寸以匹配深度图

    Args:
        image_rgb: RGB图像 (H, W, 3)
        depth_shape: 深度图形状 (H, W)

    Returns:
        resized_image: 调整后的RGB图像
    """
    if image_rgb.shape[:2] == depth_shape:
        return image_rgb

    # 使用PIL进行高质量缩放
    image_pil = Image.fromarray(image_rgb)
    resized_image_pil = image_pil.resize((depth_shape[1], depth_shape[0]), Image.Resampling.LANCZOS)
    return np.array(resized_image_pil)


def load_instances_json(instances_path: str) -> List[Dict[str, Any]]:
    """
    加载 instances.json 文件

    Args:
        instances_path: instances.json 文件路径

    Returns:
        包含所有 3D 框实例的列表
    """
    try:
        with open(instances_path, 'r', encoding='utf-8') as f:
            instances = json.load(f)
        return instances
    except FileNotFoundError:
        logging.warning(f'未找到 instances.json 文件: {instances_path}')
        return []
    except json.JSONDecodeError as e:
        logging.error(f'解析 instances.json 文件失败: {e}')
        return []


def draw_3d_box_wireframe(viser_server: viser.ViserServer, box_id: str, corners: np.ndarray,
                         color: tuple = (1.0, 0.0, 0.0), line_width: float = 0.003) -> List[str]:
    """
    绘制 3D 框的线框

    Args:
        viser_server: viser 服务器实例
        box_id: 3D 框的唯一标识符
        corners: 8x3 数组，3D 框的 8 个角点坐标
        color: 线框颜色 (r, g, b)
        line_width: 线宽

    Returns:
        创建的线条对象名称列表

    3D 框角点编号:
      7 -------- 6
      /|         /|
    4 -------- 5 |
    | |        | |
    | 3 -------|-2
    |/         |/
    0 -------- 1
    """
    line_objects = []

    # 定义 3D 框的 12 条边（连接顶点的边）
    edges = [
        # 底面 (z 较小的面)
        (0, 1), (1, 2), (2, 3), (3, 0),
        # 顶面 (z 较大的面)
        (4, 5), (5, 6), (6, 7), (7, 4),
        # 垂直边
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    # 绘制每条边
    for i, (start_idx, end_idx) in enumerate(edges):
        line_name = f'/3d_box_{box_id}_edge_{i}'
        start_point = corners[start_idx]
        end_point = corners[end_idx]

        # 创建线段
        points = np.array([start_point, end_point])
        viser_server.scene.add_spline_catmull_rom(
            line_name,
            positions=points,
            color=color,
            line_width=line_width,
            segments=1
        )
        line_objects.append(line_name)

    return line_objects


def generate_box_color(category: str) -> tuple:
    """
    根据物体类别生成颜色

    Args:
        category: 物体类别

    Returns:
        (r, g, b) 颜色元组
    """
    # 为不同类别预定义颜色
    category_colors = {
        'fan light window': (0.8, 0.2, 0.2),  # 红色
        'blind': (0.2, 0.8, 0.2),             # 绿色
        'photo frame': (0.2, 0.2, 0.8),       # 蓝色
        'door': (0.8, 0.8, 0.2),              # 黄色
        'table': (0.8, 0.2, 0.8),             # 紫色
        'chair': (0.2, 0.8, 0.8),             # 青色
        'sofa': (0.8, 0.5, 0.2),              # 橙色
        'bed': (0.5, 0.8, 0.2),               # 浅绿色
        'cabinet': (0.8, 0.2, 0.5),           # 粉色
        'shelf': (0.5, 0.2, 0.8),             # 紫蓝色
    }

    # 如果类别不在预定义中，使用哈希生成颜色
    if category not in category_colors:
        import hashlib
        hash_obj = hashlib.md5(category.encode())
        hash_hex = hash_obj.hexdigest()
        r = int(hash_hex[:2], 16) / 255.0
        g = int(hash_hex[2:4], 16) / 255.0
        b = int(hash_hex[4:6], 16) / 255.0
        return (r, g, b)

    return category_colors[category]



class PointCloudVisualizer:
    """点云可视化器"""

    def __init__(self, dataset_path: str, logger: logging.Logger, video_ids: Optional[List[str]] = None, frame_interval: int = 1):
        self.logger = logger
        self.video_ids = video_ids
        self.frame_interval = frame_interval
        self.dataset_path = dataset_path

        # 初始化数据集
        self.logger.info(f'正在初始化数据集: {dataset_path}')
        if video_ids:
            self.logger.info(f'指定的视频ID: {video_ids}')
        if frame_interval > 1:
            self.logger.info(f'帧采样间隔: {frame_interval} (每{frame_interval}帧采样1帧)')
        self._initialize_dataset(dataset_path)

        # 可视化组件
        self.viser_server = None
        self.scene_objects = set()
        self.all_points = None  # 存储合并后的所有点云坐标
        self.all_colors = None  # 存储合并后的所有点云颜色

        # 3D 框相关
        self.instances_data = {}  # 存储每个视频的 instances 数据 {video_id: instances_list}
        self.box_objects = set()  # 存储 3D 框的场景对象名称

        # GUI控件
        self.point_size_slider = None
        self.max_points_slider = None
        self.show_boxes_checkbox = None
        self.box_line_width_slider = None
        self.pointcloud_center_text = None

        self.logger.info('点云可视化器初始化完成')

    def _initialize_dataset(self, dataset_path: str):
        """初始化数据集"""
        if dataset_path == 'stream':
            self.dataset = CaptureDataset()
            self.is_stream_mode = True
            self.logger.info('使用流模式数据集')
        else:
            # 处理文件路径
            if os.path.isfile(dataset_path):
                if dataset_path.endswith('.txt'):
                    # HTTP链接文件
                    with open(dataset_path, 'r') as f:
                        dataset_files = [l.strip() for l in f.readlines()]
                    use_cache = True
                else:
                    # 单个tar文件
                    dataset_files = [dataset_path]
                    use_cache = False
            else:
                # 目录，查找tar文件
                import glob
                dataset_files = glob.glob(os.path.join(dataset_path, 'ca1m-*.tar'))
                if len(dataset_files) == 0:
                    raise ValueError(f'在 {dataset_path} 中未找到匹配的.tar文件')
                use_cache = False

            # 根据video_ids过滤数据集文件
            if self.video_ids is not None and os.path.isfile(dataset_path):
                original_count = len(dataset_files)
                dataset_files = [df for df in dataset_files
                               if Path(df).with_suffix('').name.split('-')[-1] in self.video_ids]
                self.logger.info(f'根据video_ids过滤: {original_count} -> {len(dataset_files)} 个文件')

                if len(dataset_files) == 0:
                    raise ValueError(f'根据指定的video_ids {self.video_ids} 未找到匹配的数据文件')

            # 转换为URI格式
            dataset_uris = []
            for df in dataset_files:
                if df.startswith('https://'):
                    dataset_uris.append(df)
                else:
                    dataset_uris.append(Path(df).as_uri())

            self.dataset = CubifyAnythingDataset(
                dataset_uris,
                yield_world_instances=False,
                load_arkit_depth=True,
                use_cache=use_cache
            )
            self.is_stream_mode = False
            self.logger.info(f'使用文件数据集，共 {len(dataset_files)} 个文件')

    def initialize_visualization(self, port: int):
        """初始化可视化服务器"""
        if self.viser_server is not None:
            self.logger.warning('可视化服务器已经初始化')
            return

        self.logger.info(f'初始化可视化服务器，端口: {port}')
        self.viser_server = viser.ViserServer(port=port)

        # 设置世界坐标系 (xyz为右下前)
        self.viser_server.scene.set_up_direction('+y')

        # 显示控制
        with self.viser_server.gui.add_folder('显示控制'):
            self.point_size_slider = self.viser_server.gui.add_slider(
                '点大小', min=0.001, max=0.02, step=0.001, initial_value=0.003
            )
            self.max_points_slider = self.viser_server.gui.add_slider(
                '最大点数(K)', min=100, max=1000, step=100, initial_value=500
            )

        # 3D 框控制
        with self.viser_server.gui.add_folder('3D 框控制'):
            self.show_boxes_checkbox = self.viser_server.gui.add_checkbox(
                '显示 3D 框', initial_value=True
            )
            self.box_line_width_slider = self.viser_server.gui.add_slider(
                '框线宽度', min=0.01, max=100.0, step=0.01, initial_value=10.
            )

        # 状态信息
        with self.viser_server.gui.add_folder('状态信息'):
            self.status_text = self.viser_server.gui.add_text(
                '状态', initial_value='状态: 准备就绪'
            )
            self.total_points_text = self.viser_server.gui.add_text(
                '总点数', initial_value='总点数: 0'
            )
            self.total_boxes_text = self.viser_server.gui.add_text(
                '3D 框数量', initial_value='3D 框数量: 0'
            )
            self.pointcloud_center_text = self.viser_server.gui.add_text(
                '点云中心', initial_value='点云中心: (0.00, 0.00, 0.00)'
            )
            self.interval_text = self.viser_server.gui.add_text(
                '采样间隔', initial_value=f'帧采样间隔: {self.frame_interval}'
            )

        # 绑定回调函数
        self.point_size_slider.on_update(lambda _: self.update_visualization())
        self.max_points_slider.on_update(lambda _: self.update_visualization())
        self.show_boxes_checkbox.on_update(lambda _: self.update_visualization())
        self.box_line_width_slider.on_update(lambda _: self.update_visualization())

        self.logger.info(f'可视化服务器启动完成，请访问: http://localhost:{port}')

    def load_3d_boxes(self):
        """
        加载 3D 框数据

        从每个视频的 world.gt/instances.json 文件中加载 3D 框数据
        """
        if self.dataset_path == 'stream':
            self.logger.info('流模式模式不支持 3D 框加载')
            return

        # 确定基础路径
        if os.path.isdir(self.dataset_path):
            base_path = self.dataset_path
        else:
            base_path = os.path.dirname(self.dataset_path)

        self.logger.info('开始加载 3D 框数据...')

        # 如果指定了 video_ids，只加载这些视频的数据
        target_video_ids = self.video_ids if self.video_ids else []

        # 如果没有指定 video_ids，扫描所有可能的目录
        if not target_video_ids:
            try:
                for item in os.listdir(base_path):
                    item_path = os.path.join(base_path, item)
                    if os.path.isdir(item_path) and item.isdigit():
                        target_video_ids.append(item)
            except Exception as e:
                self.logger.error(f'扫描视频目录失败: {e}')
                return

        total_boxes = 0
        for video_id in target_video_ids:
            instances_path = os.path.join(base_path, video_id, 'world.gt', 'instances.json')

            if os.path.exists(instances_path):
                instances = load_instances_json(instances_path)
                if instances:
                    self.instances_data[video_id] = instances
                    total_boxes += len(instances)
                    self.logger.info(f'视频 {video_id}: 加载了 {len(instances)} 个 3D 框')
                else:
                    self.logger.warning(f'视频 {video_id}: instances.json 文件为空或解析失败')
            else:
                self.logger.warning(f'视频 {video_id}: 未找到 instances.json 文件: {instances_path}')

        self.logger.info(f'3D 框数据加载完成，总共 {total_boxes} 个 3D 框')

        # 更新 GUI 状态
        if self.total_boxes_text:
            self.total_boxes_text.value = f'3D 框数量: {total_boxes}'

    def calculate_pointcloud_center(self) -> tuple:
        """
        计算点云的中心点坐标

        Returns:
            tuple: (x, y, z) 中心点坐标，如果没有点云数据则返回 (0, 0, 0)
        """
        if self.all_points is None or len(self.all_points) == 0:
            return (0.0, 0.0, 0.0)

        # 计算所有点的平均值作为中心点
        center = np.mean(self.all_points, axis=0)
        return tuple(center.astype(float))

    def update_pointcloud_center_display(self):
        """更新点云中心点的显示"""
        if self.pointcloud_center_text:
            center = self.calculate_pointcloud_center()
            self.pointcloud_center_text.value = f'点云中心: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})'

    def process_all_frames(self) -> bool:
        """
        一次性处理所有帧数据并进行归一化

        Returns:
            bool: 处理是否成功
        """
        try:
            self.logger.info('📦 开始处理所有帧数据...')

            # 更新状态
            if self.status_text:
                self.status_text.value = '状态: 正在处理数据...'

            all_points_list = []
            all_colors_list = []
            frame_count = 0
            processed_count = 0
            current_video_id = None

            # 遍历数据集
            for sample in self.dataset:
                try:
                    # 获取视频ID
                    video_id = sample['meta'].get('video_id', 'unknown')
                    if current_video_id != video_id:
                        current_video_id = video_id
                        self.logger.info(f'🎬 开始处理视频: {video_id}')

                    # 检查是否为世界实例数据（跳过）
                    if 'world' in sample:
                        self.logger.debug('跳过世界实例数据')
                        continue

                    frame_count += 1

                    # 间隔采样：只处理符合间隔条件的帧
                    if (frame_count - 1) % self.frame_interval != 0:
                        continue

                    processed_count += 1
                    self.logger.info(f'🔥 处理第 {processed_count} 帧 (总第 {frame_count} 帧, Video ID: {video_id})')

                    # 提取数据
                    image_tensor = sample['wide']['image'][-1]  # 取最后一帧
                    depth_tensor = sample['gt']['depth'][-1]    # 取GT深度

                    # 转换为numpy
                    image_rgb = np.moveaxis(image_tensor.numpy(), 0, -1).astype(np.uint8)
                    depth_array = depth_tensor.numpy()

                    # 获取相机参数
                    K = sample['sensor_info'].gt.depth.K[-1].numpy()  # GT深度的内参
                    RT = sample['sensor_info'].gt.RT[-1].numpy()       # 相机到传感器的位姿
                    # T_gravity = sample['sensor_info'].wide.T_gravity[-1].numpy()  # 重力对齐矩阵

                    # 处理RGB图像与深度图尺寸不一致的问题
                    if image_rgb.shape[:2] != depth_array.shape:
                        image_rgb = resize_image_to_depth(image_rgb, depth_array.shape)

                    # 转换为torch张量
                    depth_torch = torch.tensor(depth_array, dtype=torch.float32)
                    K_torch = torch.tensor(K, dtype=torch.float32)
                    RT_torch = torch.tensor(RT, dtype=torch.float32)
                    T_gravity_torch = None

                    # 投影到世界坐标系
                    world_xyz, valid = unproject_to_world(
                        depth_torch, K_torch, RT_torch, T_gravity_torch, max_depth=10.0
                    )

                    # 提取有效点
                    valid_points = world_xyz[valid].numpy()
                    valid_colors = image_rgb[valid.numpy()] / 255.0

                    if len(valid_points) > 0:
                        all_points_list.append(valid_points)
                        all_colors_list.append(valid_colors)
                        self.logger.info(f'✅ 第 {processed_count} 帧生成 {len(valid_points)} 个3D点')
                    else:
                        self.logger.warning(f'第 {processed_count} 帧没有有效的3D点')

                    # 每10帧更新一次状态
                    if processed_count % 10 == 0:
                        if self.status_text:
                            self.status_text.value = f'状态: 已处理 {processed_count}/{frame_count} 帧...'

                except Exception as e:
                    if frame_count > 0 and (frame_count - 1) % self.frame_interval == 0:
                        self.logger.error(f'❌ 处理第 {processed_count} 帧 (总第 {frame_count} 帧) 时出错: {e}')
                    continue

            if not all_points_list:
                self.logger.error('没有处理到任何有效的点云数据')
                if self.status_text:
                    self.status_text.value = '状态: 处理失败 - 无有效数据'
                return False

            # 合并所有点云
            self.logger.info('🔄 合并所有点云数据...')
            self.all_points = np.concatenate(all_points_list, axis=0)
            self.all_colors = np.concatenate(all_colors_list, axis=0)

            self.logger.info(f'📊 总共生成 {len(self.all_points)} 个3D点，处理了 {processed_count} 帧 (跳过了 {frame_count - processed_count} 帧)')

            self.logger.info(f'🏆 所有数据处理完成！总共 {len(self.all_points)} 个点')

            # 更新GUI状态
            if self.status_text:
                self.status_text.value = '状态: 处理完成'
            if self.total_points_text:
                self.total_points_text.value = f'总点数: {len(self.all_points)}'

            # 更新点云中心点显示
            self.update_pointcloud_center_display()

            return True

        except Exception as e:
            self.logger.error(f'❌ 处理所有帧时出错: {e}')
            if self.status_text:
                self.status_text.value = '状态: 处理失败'
            return False



    def update_visualization(self):
        """更新可视化显示"""
        if self.viser_server is None:
            return

        # 清除现有的场景对象（viser 会自动覆盖同名对象）
        self.scene_objects.clear()
        self.box_objects.clear()

        # 更新点云
        if self.all_points is not None and len(self.all_points) > 0:
            point_size = self.point_size_slider.value if self.point_size_slider else 0.003
            max_points_k = self.max_points_slider.value if self.max_points_slider else 100
            max_points = max_points_k * 1000

            # 准备显示的点云数据
            display_points = self.all_points
            display_colors = self.all_colors

            # 如果点数太多，进行下采样
            if len(display_points) > max_points:
                indices = np.random.choice(len(display_points), max_points, replace=False)
                display_points = display_points[indices]
                if display_colors is not None:
                    display_colors = display_colors[indices]
                self.logger.info(f'下采样点云: {len(self.all_points)} -> {len(display_points)} 个点')

            # 添加到场景
            point_cloud_name = '/world_pointcloud'
            if display_colors is not None:
                self.viser_server.scene.add_point_cloud(
                    point_cloud_name,
                    points=display_points,
                    colors=display_colors,
                    point_size=point_size,
                )
            else:
                # 当没有颜色时，使用默认颜色
                default_colors = np.ones((len(display_points), 3)) * 0.5  # 灰色
                self.viser_server.scene.add_point_cloud(
                    point_cloud_name,
                    points=display_points,
                    colors=default_colors,
                    point_size=point_size,
                )
            self.scene_objects.add(point_cloud_name)
            self.logger.info(f'更新可视化: 显示 {len(display_points)} 个点')

            # 更新点云中心点显示
            self.update_pointcloud_center_display()
        else:
            self.logger.warning('没有点云数据可以显示')
            # 如果没有点云数据，显示默认中心点
            if self.pointcloud_center_text:
                self.pointcloud_center_text.value = '点云中心: (0.00, 0.00, 0.00)'

        # 更新 3D 框
        show_boxes = self.show_boxes_checkbox.value if self.show_boxes_checkbox else True
        if show_boxes and self.instances_data:
            box_line_width = self.box_line_width_slider.value if self.box_line_width_slider else 0.003

            total_boxes_displayed = 0
            for video_id, instances in self.instances_data.items():
                for instance in instances:
                    box_id = instance['id']
                    category = instance.get('category', 'unknown')
                    corners = np.array(instance['corners'])

                    # 生成颜色
                    color = generate_box_color(category)

                    # 绘制 3D 框
                    try:
                        line_objects = draw_3d_box_wireframe(
                            self.viser_server,
                            f'{video_id}_{box_id}',
                            corners,
                            color,
                            box_line_width
                        )
                        self.box_objects.update(line_objects)
                        total_boxes_displayed += 1
                    except Exception as e:
                        self.logger.error(f'绘制 3D 框失败 (视频 {video_id}, 框 {box_id}): {e}')

            self.logger.info(f'更新可视化: 显示 {total_boxes_displayed} 个 3D 框')
        else:
            self.logger.info('3D 框显示已关闭或无 3D 框数据')




def main():
    parser = argparse.ArgumentParser(description='可视化世界坐标系下的点云')
    parser.add_argument('dataset_path',
                       help='数据集路径：目录路径（包含.tar文件）、单个tar文件路径、txt文件路径（包含HTTP链接）或"stream"（流模式）')
    parser.add_argument('--port', type=int, default=8080,
                       help='可视化服务器端口 (默认: 8080)')
    parser.add_argument('--video-ids', nargs='+',
                       help='要处理的视频ID子集（默认处理全部）。如果指定了单个tar文件或使用流模式则忽略此参数')
    parser.add_argument('--frame-interval', type=int, default=1,
                       help='帧采样间隔 (默认: 1，即处理所有帧。设置为2表示每2帧采样1帧，以此类推)')

    args = parser.parse_args()

    # 设置日志
    logger = setup_logging()
    logger.info('=' * 80)
    logger.info('点云可视化程序启动')
    logger.info(f'数据集路径: {args.dataset_path}')
    logger.info(f'可视化端口: {args.port}')
    logger.info(f'帧采样间隔: {args.frame_interval}')
    logger.info('=' * 80)

    try:
        # 创建可视化器
        visualizer = PointCloudVisualizer(args.dataset_path, logger, args.video_ids, args.frame_interval)

        # 初始化可视化
        visualizer.initialize_visualization(args.port)

        # 自动处理所有帧
        logger.info('开始处理所有帧数据...')
        success = visualizer.process_all_frames()

        if success:
            # 加载 3D 框数据
            logger.info('开始加载 3D 框数据...')
            visualizer.load_3d_boxes()

            # 更新可视化显示
            visualizer.update_visualization()
            logger.info('数据处理和可视化完成！')
            logger.info('可以通过GUI控制点大小、最大显示点数和 3D 框显示')
        else:
            logger.error('数据处理失败')
            return

        # 保持服务器运行
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info('正在关闭可视化程序...')

    except Exception as e:
        logger.error(f'程序执行出错: {e}')
        raise
    finally:
        logger.info('=' * 80)
        logger.info('点云可视化程序结束')
        logger.info('=' * 80)


if __name__ == '__main__':
    main()
