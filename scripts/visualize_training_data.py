"""
Visualize bimanual training dataset (zarr.zip):
  - Top row: camera0 RGB | camera1 RGB
  - Bottom row: 3D coordinate frames for absolute poses | 3D coordinate frames for wrt poses
  - Slider + Play/Pause for playback

WRT poses are computed exactly as in UmiDataset.__getitem__:
  rel_obs_pose_mat = convert_pose_mat_rep(
      pose_mat,
      base_pose_mat=other_pose_mat[-1],
      pose_rep='relative',
      backward=False)
  i.e. inv(other_pose_mat[-1]) @ pose_mat

Usage:
    python scripts/visualize_training_data.py -d /path/to/dataset.zarr.zip -e 0
"""

import os
import sys
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from mpl_toolkits.mplot3d import Axes3D
import scipy.spatial.transform as st
import zarr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "universal_manipulation_interface"))
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs
register_codecs()

from utils.pose_repr_util import convert_pose_mat_rep
from utils.pose_util import pose_to_mat, mat_to_pose10d


AXIS_LEN = 0.15


def load_zarr_episode(dataset_path, episode_id):
    """Load a single episode from zarr.zip dataset."""
    store = zarr.ZipStore(dataset_path, mode="r")
    root = zarr.group(store)

    episode_ends = root["meta"]["episode_ends"][:]
    n_episodes = len(episode_ends)
    print(f"Dataset has {n_episodes} episodes")

    if episode_id >= n_episodes:
        print(f"Episode {episode_id} not found (max: {n_episodes - 1})")
        store.close()
        return None, None

    start_idx = 0 if episode_id == 0 else int(episode_ends[episode_id - 1])
    end_idx = int(episode_ends[episode_id])
    ep_len = end_idx - start_idx
    print(f"Episode {episode_id}: steps {start_idx}~{end_idx} (length={ep_len})")

    data_keys = list(root["data"].keys())
    print(f"Data keys: {data_keys}")

    episode = {}
    for key in data_keys:
        episode[key] = root["data"][key][start_idx:end_idx]

    store.close()
    return episode, n_episodes


def rot6d_to_rotvec(rot6d):
    """Convert 6D rotation representation to rotation vector."""
    a1 = rot6d[:3]
    a2 = rot6d[3:6]
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + 1e-8)
    b3 = np.cross(b1, b2)
    R = np.stack([b1, b2, b3], axis=-1)
    return st.Rotation.from_matrix(R).as_rotvec()


def draw_frame(ax, pos, rot_vec, length=AXIS_LEN, label=None, alpha=1.0):
    """Draw a 3D coordinate frame (RGB = XYZ) at given position and rotation."""
    R = st.Rotation.from_rotvec(rot_vec).as_matrix()
    colors = ["r", "g", "b"]
    for i in range(3):
        direction = R[:, i] * length
        ax.quiver(
            pos[0], pos[1], pos[2],
            direction[0], direction[1], direction[2],
            color=colors[i], alpha=alpha, linewidth=2, arrow_length_ratio=0.15,
        )
    if label is not None:
        ax.text(pos[0], pos[1], pos[2] + length * 1.3, label,
                fontsize=7, ha="center", color="black", alpha=alpha)


def draw_trail(ax, positions, color, alpha=0.3):
    """Draw a faded trajectory trail."""
    if len(positions) > 1:
        pts = np.array(positions)
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=color, alpha=alpha, linewidth=1)


def compute_wrt_poses(episode, n_steps):
    """
    Compute wrt poses exactly as in UmiDataset.__getitem__:
      For each robot_id, for each other_robot_id:
        pose_mat = pose_to_mat(concat(eef_pos, eef_rot_axis_angle))
        other_pose_mat = pose_to_mat(concat(other_eef_pos, other_eef_rot_axis_angle))
        rel_obs_pose_mat = convert_pose_mat_rep(
            pose_mat, base_pose_mat=other_pose_mat[-1],
            pose_rep='relative', backward=False)
        rel_obs_pose = mat_to_pose10d(rel_obs_pose_mat)
        wrt_pos = rel_obs_pose[:, :3]
        wrt_rot = rel_obs_pose[:, 3:]  # 6D rotation
    """
    result = {}

    # Detect how many robots
    robot_ids = []
    for key in episode.keys():
        if key.endswith("_eef_pos"):
            rid = int(key.split("_")[0].replace("robot", ""))
            robot_ids.append(rid)
    robot_ids = sorted(robot_ids)

    for robot_id in robot_ids:
        pose_mat = pose_to_mat(np.concatenate([
            episode[f"robot{robot_id}_eef_pos"],
            episode[f"robot{robot_id}_eef_rot_axis_angle"],
        ], axis=-1))

        for other_robot_id in robot_ids:
            if robot_id == other_robot_id:
                continue
            other_pose_mat = pose_to_mat(np.concatenate([
                episode[f"robot{other_robot_id}_eef_pos"],
                episode[f"robot{other_robot_id}_eef_rot_axis_angle"],
            ], axis=-1))

            rel_obs_pose_mat = convert_pose_mat_rep(
                pose_mat,
                base_pose_mat=other_pose_mat[-1],
                pose_rep="relative",
                backward=False,
            )
            rel_obs_pose = mat_to_pose10d(rel_obs_pose_mat)
            result[f"robot{robot_id}_wrt_pos_{other_robot_id}"] = rel_obs_pose[:, :3]
            result[f"robot{robot_id}_wrt_rot_{other_robot_id}"] = rel_obs_pose[:, 3:]

    return result


def visualize_episode(dataset_path, episode_id):
    episode, n_episodes = load_zarr_episode(dataset_path, episode_id)
    if episode is None:
        return

    # Detect robots and cameras
    robot_ids = sorted([
        int(k.split("_")[0].replace("robot", ""))
        for k in episode.keys() if k.endswith("_eef_pos")
    ])
    cam_keys = sorted([k for k in episode.keys() if k.endswith("_rgb")])
    n_steps = len(episode[f"robot{robot_ids[0]}_eef_pos"])
    print(f"Robots: {robot_ids}, Cameras: {cam_keys}, Steps: {n_steps}")

    # Extract data
    pos_r0 = episode["robot0_eef_pos"]
    rot_r0 = episode["robot0_eef_rot_axis_angle"]
    pos_r1 = episode.get("robot1_eef_pos", None)
    rot_r1 = episode.get("robot1_eef_rot_axis_angle", None)

    # Compute wrt poses (exactly as training code)
    wrt = compute_wrt_poses(episode, n_steps)
    has_wrt = f"robot0_wrt_pos_1" in wrt and pos_r1 is not None

    # Camera images
    cam0_imgs = episode.get("camera0_rgb", None)
    cam1_imgs = episode.get("camera1_rgb", None)

    # Layout: 2 rows x 2 cols
    fig = plt.figure(figsize=(16, 10))
    plt.subplots_adjust(bottom=0.13, hspace=0.25, wspace=0.15)

    ax_cam0 = fig.add_subplot(2, 2, 1)
    ax_cam1 = fig.add_subplot(2, 2, 2)
    ax_abs = fig.add_subplot(2, 2, 3, projection="3d")
    ax_wrt = fig.add_subplot(2, 2, 4, projection="3d")

    # Camera images
    if cam0_imgs is not None:
        im0_handle = ax_cam0.imshow(cam0_imgs[0])
    ax_cam0.set_title("camera0", fontsize=11)
    ax_cam0.axis("off")

    if cam1_imgs is not None:
        im1_handle = ax_cam1.imshow(cam1_imgs[0])
    ax_cam1.set_title("camera1", fontsize=11)
    ax_cam1.axis("off")

    fig.suptitle(f"Training Data — Episode {episode_id}/{n_episodes-1} — Step 0/{n_steps-1}", fontsize=13)

    # Compute axis limits for absolute poses (already in same world frame)
    all_pos = [pos_r0]
    if pos_r1 is not None:
        all_pos.append(pos_r1)
    all_abs_pos = np.concatenate(all_pos, axis=0)
    abs_center = all_abs_pos.mean(axis=0)
    abs_range = max((all_abs_pos.max(axis=0) - all_abs_pos.min(axis=0)).max() / 2.0, 0.05) * 1.3

    # Compute axis limits for wrt poses
    if has_wrt:
        all_wrt_pos = np.concatenate([wrt["robot0_wrt_pos_1"], wrt["robot1_wrt_pos_0"]], axis=0)
        wrt_center = all_wrt_pos.mean(axis=0)
        wrt_range = max((all_wrt_pos.max(axis=0) - all_wrt_pos.min(axis=0)).max() / 2.0, 0.05) * 1.3

    def draw_3d_abs(idx):
        ax_abs.cla()
        ax_abs.set_title("Absolute Poses (world frame)", fontsize=10)
        ax_abs.set_xlabel("X"); ax_abs.set_ylabel("Y"); ax_abs.set_zlabel("Z")

        draw_trail(ax_abs, pos_r0[:idx+1], color="blue")
        draw_frame(ax_abs, pos_r0[idx], rot_r0[idx], label="R0 (Right)")
        ax_abs.scatter(*pos_r0[0], c="blue", s=40, marker="^", alpha=0.5)

        if pos_r1 is not None:
            draw_trail(ax_abs, pos_r1[:idx+1], color="red")
            draw_frame(ax_abs, pos_r1[idx], rot_r1[idx], label="R1 (Left)")
            ax_abs.scatter(*pos_r1[0], c="red", s=40, marker="^", alpha=0.5)

        ax_abs.set_xlim3d([abs_center[0] - abs_range, abs_center[0] + abs_range])
        ax_abs.set_ylim3d([abs_center[1] - abs_range, abs_center[1] + abs_range])
        ax_abs.set_zlim3d([abs_center[2] - abs_range, abs_center[2] + abs_range])

    def draw_3d_wrt(idx):
        ax_wrt.cla()
        ax_wrt.set_title("Cross-Arm Relative Poses (wrt)", fontsize=10)
        ax_wrt.set_xlabel("X"); ax_wrt.set_ylabel("Y"); ax_wrt.set_zlabel("Z")

        if not has_wrt:
            ax_wrt.text(0, 0, 0, "No wrt data (single arm)", fontsize=12, ha="center")
            return

        wrt_pos_r0 = wrt["robot0_wrt_pos_1"]
        wrt_rot_r0 = wrt["robot0_wrt_rot_1"]
        wrt_pos_r1 = wrt["robot1_wrt_pos_0"]
        wrt_rot_r1 = wrt["robot1_wrt_rot_0"]

        draw_trail(ax_wrt, wrt_pos_r0[:idx+1], color="blue")
        draw_trail(ax_wrt, wrt_pos_r1[:idx+1], color="red")

        # Convert 6D rotation to rotvec for drawing
        r0_rotvec = rot6d_to_rotvec(wrt_rot_r0[idx])
        r1_rotvec = rot6d_to_rotvec(wrt_rot_r1[idx])

        draw_frame(ax_wrt, wrt_pos_r0[idx], r0_rotvec, label="R0 wrt R1")
        draw_frame(ax_wrt, wrt_pos_r1[idx], r1_rotvec, label="R1 wrt R0")

        ax_wrt.scatter(*wrt_pos_r0[0], c="blue", s=40, marker="^", alpha=0.5)
        ax_wrt.scatter(*wrt_pos_r1[0], c="red", s=40, marker="^", alpha=0.5)

        ax_wrt.set_xlim3d([wrt_center[0] - wrt_range, wrt_center[0] + wrt_range])
        ax_wrt.set_ylim3d([wrt_center[1] - wrt_range, wrt_center[1] + wrt_range])
        ax_wrt.set_zlim3d([wrt_center[2] - wrt_range, wrt_center[2] + wrt_range])

    # Initial draw
    draw_3d_abs(0)
    draw_3d_wrt(0)

    # Slider
    ax_slider = plt.axes([0.15, 0.04, 0.55, 0.03])
    slider = Slider(ax_slider, "Step", 0, n_steps - 1, valinit=0, valstep=1, valfmt="%d")

    # Play/Pause
    ax_btn = plt.axes([0.78, 0.03, 0.08, 0.04])
    btn = Button(ax_btn, "Play")
    playing = {"val": False, "timer": None}

    def update(val):
        idx = int(slider.val)
        if cam0_imgs is not None:
            im0_handle.set_data(cam0_imgs[idx])
        if cam1_imgs is not None:
            im1_handle.set_data(cam1_imgs[idx])
        draw_3d_abs(idx)
        draw_3d_wrt(idx)
        fig.suptitle(f"Training Data — Episode {episode_id}/{n_episodes-1} — Step {idx}/{n_steps-1}", fontsize=13)
        fig.canvas.draw_idle()

    def toggle_play(event):
        if playing["val"]:
            playing["val"] = False
            if playing["timer"] is not None:
                playing["timer"].stop()
                playing["timer"] = None
            btn.label.set_text("Play")
        else:
            playing["val"] = True
            btn.label.set_text("Pause")

            def step(frame):
                if not playing["val"]:
                    return
                idx = int(slider.val)
                next_idx = (idx + 1) % n_steps
                slider.set_val(next_idx)

            timer = fig.canvas.new_timer(interval=300)
            timer.add_callback(step, None)
            timer.start()
            playing["timer"] = timer

    slider.on_changed(update)
    btn.on_clicked(toggle_play)

    def on_key(event):
        idx = int(slider.val)
        if event.key == "right":
            slider.set_val(min(idx + 1, n_steps - 1))
        elif event.key == "left":
            slider.set_val(max(idx - 1, 0))
        elif event.key == " ":
            toggle_play(event)

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize bimanual training dataset (zarr.zip)")
    parser.add_argument("-d", "--dataset", required=True, help="Path to dataset.zarr.zip")
    parser.add_argument("-e", "--episode", type=int, default=0, help="Episode ID to visualize (default: 0)")
    args = parser.parse_args()

    visualize_episode(args.dataset, args.episode)
