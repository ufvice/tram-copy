import os
import sys
import argparse
import torch
import numpy as np
import cv2
from glob import glob
from tqdm import tqdm
from pycocotools import mask as masktool

# 引入 TRAM 的库函数
# 必须确保脚本在 TRAM 根目录下运行，或者将根目录加入 PYTHONPATH
sys.path.append(os.getcwd())

from lib.pipeline import video2frames, detect_segment_track
from lib.camera import run_metric_slam, calibrate_intrinsics, align_cam_to_world
from lib.utils import (
    rotation_conversions as geo,
)  # 假设 TRAM lib 中有此工具，若无下文提供了替代实现


def parse_args():
    parser = argparse.ArgumentParser(
        description="利用 TRAM Camera Pipeline 修正 SMPL-X 世界坐标系轨迹"
    )
    parser.add_argument(
        "--video_folder", type=str, required=True, help="存放原始视频文件的文件夹路径"
    )
    parser.add_argument(
        "--predict_path", type=str, required=True, help="待修正的 predict.pt 文件路径"
    )
    parser.add_argument(
        "--output_path", type=str, required=True, help="修正后的 predict.pt 保存路径"
    )
    parser.add_argument(
        "--temp_dir",
        type=str,
        default="temp_process",
        help="中间过程产生的临时文件存放目录",
    )
    parser.add_argument(
        "--static_camera",
        action="store_true",
        help="如果已知是静态相机，可开启此选项加速",
    )
    return parser.parse_args()


def axis_angle_to_matrix(axis_angle):
    """
    简单的轴角转旋转矩阵工具，替代依赖。
    Input: (B, 3)
    Output: (B, 3, 3)
    """
    return geo.axis_angle_to_matrix(axis_angle)


def matrix_to_axis_angle(matrix):
    """
    旋转矩阵转轴角工具
    Input: (B, 3, 3)
    Output: (B, 3)
    """
    return geo.matrix_to_axis_angle(matrix)


def estimate_camera_trajectory(video_path, temp_root, device="cuda"):
    """
    复用 scripts/estimate_camera.py 的核心逻辑，计算 World-to-Camera 的变换矩阵

    """
    seq_name = os.path.splitext(os.path.basename(video_path))[0]
    seq_folder = os.path.join(temp_root, seq_name)
    img_folder = os.path.join(seq_folder, "images")

    os.makedirs(seq_folder, exist_ok=True)
    os.makedirs(img_folder, exist_ok=True)

    # 1. 视频转图片帧
    print(f"--> Extracting frames for {seq_name}...")
    if len(glob(f"{img_folder}/*.jpg")) == 0:
        video2frames(video_path, img_folder)
    imgfiles = sorted(glob(f"{img_folder}/*.jpg"))

    # 2. 检测、分割与追踪 (ViTDet + SAM + DEVA)
    print(f"--> Detecting and Tracking for {seq_name}...")
    # 注意：这里会调用 heavy models，需确保显存充足
    # 如果之前跑过，这里可以加逻辑跳过
    boxes_, masks_, tracks_ = detect_segment_track(
        imgfiles, seq_folder, thresh=0.25, min_size=100, save_vos=False, device=device
    )

    # 3. Masked DROID-SLAM
    print(f"--> Running Masked SLAM for {seq_name}...")
    masks = np.array([masktool.decode(m) for m in masks_])
    masks = torch.from_numpy(masks)

    # 标定内参
    cam_int, is_static = calibrate_intrinsics(
        img_folder, masks, is_static=False
    )  # 默认非静态，除非外部指定

    # 运行 SLAM
    # cam_R, cam_T 是 Camera 在 SLAM 坐标系下的位姿
    cam_R, cam_T = run_metric_slam(
        img_folder, masks=masks, calib=cam_int, is_static=is_static
    )

    # 4. 对齐到世界坐标系 (Gravity Alignment)
    # wd_cam_R: Camera 到 World 的旋转 (即 R_wc)
    # wd_cam_T: Camera 到 World 的平移 (即 T_wc)
    wd_cam_R, wd_cam_T, spec_f = align_cam_to_world(imgfiles[0], cam_R, cam_T)

    return wd_cam_R.float().to(device), wd_cam_T.float().to(device)


def apply_camera_to_smpl(smpl_data_c, R_wc, T_wc):
    """
    将相机系下的 SMPL 参数变换到世界系
    公式: V_world = R_wc * V_cam + T_wc
    """
    # 1. 获取相机系参数
    # 假设 smpl_data_c 中的 Tensor 都在 CPU 或 CUDA，需统一设备
    device = R_wc.device
    transl_c = smpl_data_c["transl"].to(device)  # (T, 3)
    global_orient_c = smpl_data_c["global_orient"].to(device)  # (T, 3)

    seq_len = transl_c.shape[0]
    # 截断或填充逻辑：确保长度一致
    if R_wc.shape[0] != seq_len:
        min_len = min(R_wc.shape[0], seq_len)
        print(
            f"Warning: Length mismatch. SLAM={R_wc.shape[0]}, SMPL={seq_len}. Truncating to {min_len}."
        )
        R_wc = R_wc[:min_len]
        T_wc = T_wc[:min_len]
        transl_c = transl_c[:min_len]
        global_orient_c = global_orient_c[:min_len]

    # 2. 变换平移 (Translation)
    # T_w = R_wc @ T_c + T_wc
    # transl_c 需要视为列向量进行旋转
    transl_w = torch.einsum("bij,bj->bi", R_wc, transl_c) + T_wc

    # 3. 变换旋转 (Global Orientation)
    # R_body_w = R_wc @ R_body_c
    rot_mat_c = axis_angle_to_matrix(global_orient_c)  # (T, 3, 3)
    rot_mat_w = torch.bmm(R_wc, rot_mat_c)  # (T, 3, 3)
    global_orient_w = matrix_to_axis_angle(rot_mat_w)  # (T, 3)

    # 4. 构造新的 smpl_data_w
    # 深拷贝原始数据，避免修改其他字段(如 betas, body_pose 不变)
    smpl_data_w = {
        k: v.clone() if torch.is_tensor(v) else v for k, v in smpl_data_c.items()
    }

    # 截断其他长度相关的字段
    if smpl_data_w["body_pose"].shape[0] > min_len:
        for k, v in smpl_data_w.items():
            if torch.is_tensor(v) and v.shape[0] > min_len:
                smpl_data_w[k] = v[:min_len]

    # 更新世界系特有字段
    smpl_data_w["transl"] = transl_w.cpu()
    smpl_data_w["global_orient"] = global_orient_w.cpu()

    return smpl_data_w


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 加载预测文件
    print(f"Loading prediction from {args.predict_path}...")
    predictions = torch.load(args.predict_path, map_location="cpu")
    new_predictions = {}

    # 获取视频列表
    video_files = sorted(glob(os.path.join(args.video_folder, "*")))
    video_map = {os.path.splitext(os.path.basename(f))[0]: f for f in video_files}

    # 2. 遍历序列进行修正
    for seq_name, data in tqdm(predictions.items(), desc="Processing Sequences"):
        if seq_name not in video_map:
            print(f"Skipping {seq_name}: Video not found in {args.video_folder}")
            new_predictions[seq_name] = data  # 保持原样
            continue

        video_path = video_map[seq_name]
        smpl_data_c = data["smplx_data_c"]  # 取出相机系数据作为源

        try:
            # A. 计算世界坐标系下的相机轨迹 (R_wc, T_wc)
            # 这是核心：利用 TRAM 的 SLAM 能力
            R_wc, T_wc = estimate_camera_trajectory(video_path, args.temp_dir, device)

            # B. 将相机轨迹应用到人体参数上，生成 smplx_data_w
            smpl_data_w_new = apply_camera_to_smpl(smpl_data_c, R_wc, T_wc)

            # C. 保存
            new_predictions[seq_name] = {
                "smplx_data_c": smpl_data_c,  # 保持原相机系数据不变
                "smplx_data_w": smpl_data_w_new,  # 替换为 TRAM 增强后的世界系数据
            }

        except Exception as e:
            print(f"Error processing {seq_name}: {e}")
            # 如果出错，保留原始数据防止文件损坏
            new_predictions[seq_name] = data

    # 3. 保存新文件
    print(f"Saving enhanced predictions to {args.output_path}...")
    torch.save(new_predictions, args.output_path)
    print("Done.")


if __name__ == "__main__":
    main()
