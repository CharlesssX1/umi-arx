"""
Visualize bimanual inference data:
  - Top row: camera0 RGB | camera1 RGB
  - Bottom row: 3D coordinate frames for absolute poses | 3D coordinate frames for wrt poses
  - Slider + Play/Pause for playback

Usage:
    python scripts/visualize_inference.py -d data/experiments/DATE10 -e 0
"""

import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from mpl_toolkits.mplot3d import Axes3D
import scipy.spatial.transform as st


AXIS_LEN = 0.15  # length of coordinate frame axes in meters


def load_episode_data(data_dir, episode_id):
    """Load all iteration data for a given episode."""
    obs_dir = os.path.join(data_dir, "obs", str(episode_id))
    if not os.path.exists(obs_dir):
        print(f"Obs directory not found: {obs_dir}")
        return None

    obs_files = sorted(
        glob.glob(os.path.join(obs_dir, "*.npy")),
        key=lambda x: int(os.path.basename(x).split(".")[0]),
    )
    obs_list = [np.load(f, allow_pickle=True).item() for f in obs_files]
    print(f"Loaded {len(obs_list)} iterations for episode {episode_id}")
    return obs_list


def to_uint8(img):
    if img.dtype in (np.float32, np.float64):
        return np.clip(img * 255, 0, 255).astype(np.uint8)
    return img


def draw_frame(ax, pos, rot_vec, length=AXIS_LEN, label=None, alpha=1.0):
    """Draw a 3D coordinate frame (RGB = XYZ) at given position and rotation."""
    R = st.Rotation.from_rotvec(rot_vec).as_matrix()
    colors = ["r", "g", "b"]  # X=red, Y=green, Z=blue
    axis_labels = ["X", "Y", "Z"]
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


def set_axes_equal(ax):
    """Set 3D axes to equal aspect ratio."""
    limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    center = limits.mean(axis=1)
    max_range = (limits[:, 1] - limits[:, 0]).max() / 2.0
    ax.set_xlim3d([center[0] - max_range, center[0] + max_range])
    ax.set_ylim3d([center[1] - max_range, center[1] + max_range])
    ax.set_zlim3d([center[2] - max_range, center[2] + max_range])


def extract_all_data(obs_list):
    """Extract all poses and images from obs_list."""
    data = {
        "pos_r0": [], "rot_r0": [],
        "pos_r1": [], "rot_r1": [],
        "wrt_pos_r0": [], "wrt_rot_r0": [],
        "wrt_pos_r1": [], "wrt_rot_r1": [],
        "cam0": [], "cam1": [],
    }
    for obs_data in obs_list:
        obs = obs_data["obs"]
        obs_np = obs_data["obs_dict_np"]

        data["pos_r0"].append(obs["robot0_eef_pos"][-1])
        data["rot_r0"].append(obs["robot0_eef_rot_axis_angle"][-1])
        data["pos_r1"].append(obs["robot1_eef_pos"][-1])
        data["rot_r1"].append(obs["robot1_eef_rot_axis_angle"][-1])

        if "robot0_eef_pos_wrt1" in obs_np:
            data["wrt_pos_r0"].append(obs_np["robot0_eef_pos_wrt1"][-1])
        if "robot0_eef_rot_axis_angle_wrt1" in obs_np:
            data["wrt_rot_r0"].append(obs_np["robot0_eef_rot_axis_angle_wrt1"][-1])
        if "robot1_eef_pos_wrt0" in obs_np:
            data["wrt_pos_r1"].append(obs_np["robot1_eef_pos_wrt0"][-1])
        if "robot1_eef_rot_axis_angle_wrt0" in obs_np:
            data["wrt_rot_r1"].append(obs_np["robot1_eef_rot_axis_angle_wrt0"][-1])

        if "camera0_rgb" in obs:
            data["cam0"].append(to_uint8(obs["camera0_rgb"][-1]))
        if "camera1_rgb" in obs:
            data["cam1"].append(to_uint8(obs["camera1_rgb"][-1]))

    for k in data:
        if len(data[k]) > 0 and isinstance(data[k][0], np.ndarray):
            data[k] = np.array(data[k])
    return data


def visualize_episode(data_dir, episode_id):
    obs_list = load_episode_data(data_dir, episode_id)
    if obs_list is None or len(obs_list) == 0:
        print("No data to visualize.")
        return

    n_steps = len(obs_list)
    print(f"\n--- Episode {episode_id}: {n_steps} steps ---")
    print(f"tx_robot1_robot0:\n{obs_list[0]['tx_robot1_robot0']}")

    data = extract_all_data(obs_list)
    has_wrt = len(data["wrt_pos_r0"]) == n_steps
    has_cam0 = len(data["cam0"]) == n_steps
    has_cam1 = len(data["cam1"]) == n_steps

    # Transform robot1 poses into robot0's base frame
    tx = obs_list[0]["tx_robot1_robot0"]  # 4x4: robot1_base in robot0_base
    pos_r1_in_r0 = []
    rot_r1_in_r0 = []
    for i in range(n_steps):
        # Build 4x4 for robot1 tcp in robot1 base
        R1 = st.Rotation.from_rotvec(data["rot_r1"][i]).as_matrix()
        T1 = np.eye(4)
        T1[:3, :3] = R1
        T1[:3, 3] = data["pos_r1"][i]
        # Transform to robot0 base: T_r0_tcp1 = tx @ T1
        T1_in_r0 = tx @ T1
        pos_r1_in_r0.append(T1_in_r0[:3, 3])
        rot_r1_in_r0.append(st.Rotation.from_matrix(T1_in_r0[:3, :3]).as_rotvec())
    data["pos_r1_in_r0"] = np.array(pos_r1_in_r0)
    data["rot_r1_in_r0"] = np.array(rot_r1_in_r0)

    # Layout: 2 rows x 2 cols
    #   [cam0]  [cam1]
    #   [3D abs] [3D wrt]
    fig = plt.figure(figsize=(16, 10))
    plt.subplots_adjust(bottom=0.13, hspace=0.25, wspace=0.15)

    ax_cam0 = fig.add_subplot(2, 2, 1)
    ax_cam1 = fig.add_subplot(2, 2, 2)
    ax_abs = fig.add_subplot(2, 2, 3, projection="3d")
    ax_wrt = fig.add_subplot(2, 2, 4, projection="3d")

    # Initial camera images
    if has_cam0:
        im0_handle = ax_cam0.imshow(data["cam0"][0])
    ax_cam0.set_title("camera0", fontsize=11)
    ax_cam0.axis("off")

    if has_cam1:
        im1_handle = ax_cam1.imshow(data["cam1"][0])
    ax_cam1.set_title("camera1", fontsize=11)
    ax_cam1.axis("off")

    fig.suptitle(f"Episode {episode_id} — Step 0/{n_steps-1}", fontsize=13)

    # Compute global axis limits using unified frame (robot0 base)
    all_abs_pos = np.concatenate([data["pos_r0"], data["pos_r1_in_r0"]], axis=0)
    abs_center = all_abs_pos.mean(axis=0)
    abs_range = max((all_abs_pos.max(axis=0) - all_abs_pos.min(axis=0)).max() / 2.0, 0.05) * 1.3

    if has_wrt:
        all_wrt_pos = np.concatenate([data["wrt_pos_r0"], data["wrt_pos_r1"]], axis=0)
        wrt_center = all_wrt_pos.mean(axis=0)
        wrt_range = max((all_wrt_pos.max(axis=0) - all_wrt_pos.min(axis=0)).max() / 2.0, 0.05) * 1.3

    def draw_3d_abs(idx):
        ax_abs.cla()
        ax_abs.set_title("Absolute Poses (robot0 base frame)", fontsize=10)
        ax_abs.set_xlabel("X"); ax_abs.set_ylabel("Y"); ax_abs.set_zlabel("Z")

        # Trails up to current step (both in robot0 base frame)
        draw_trail(ax_abs, data["pos_r0"][:idx+1], color="blue")
        draw_trail(ax_abs, data["pos_r1_in_r0"][:idx+1], color="red")

        # Current frames
        draw_frame(ax_abs, data["pos_r0"][idx], data["rot_r0"][idx], label="R0 (Right)")
        draw_frame(ax_abs, data["pos_r1_in_r0"][idx], data["rot_r1_in_r0"][idx], label="R1 (Left)")

        # Start markers
        ax_abs.scatter(*data["pos_r0"][0], c="blue", s=40, marker="^", alpha=0.5)
        ax_abs.scatter(*data["pos_r1_in_r0"][0], c="red", s=40, marker="^", alpha=0.5)

        ax_abs.set_xlim3d([abs_center[0] - abs_range, abs_center[0] + abs_range])
        ax_abs.set_ylim3d([abs_center[1] - abs_range, abs_center[1] + abs_range])
        ax_abs.set_zlim3d([abs_center[2] - abs_range, abs_center[2] + abs_range])

    def draw_3d_wrt(idx):
        ax_wrt.cla()
        ax_wrt.set_title("Cross-Arm Relative Poses (wrt)", fontsize=10)
        ax_wrt.set_xlabel("X"); ax_wrt.set_ylabel("Y"); ax_wrt.set_zlabel("Z")

        if not has_wrt:
            ax_wrt.text(0, 0, 0, "No wrt data", fontsize=12, ha="center")
            return

        draw_trail(ax_wrt, data["wrt_pos_r0"][:idx+1], color="blue")
        draw_trail(ax_wrt, data["wrt_pos_r1"][:idx+1], color="red")

        # wrt poses are 10D (pos3 + rot6d), extract pos only for position;
        # rotation needs rot6d->rotvec conversion
        wrt_r0_rot = data["wrt_rot_r0"][idx] if len(data["wrt_rot_r0"]) == n_steps else np.zeros(3)
        wrt_r1_rot = data["wrt_rot_r1"][idx] if len(data["wrt_rot_r1"]) == n_steps else np.zeros(3)

        # wrt_rot is 6D rotation representation from mat_to_pose10d, convert to rotvec
        if len(wrt_r0_rot) == 6:
            wrt_r0_rot = rot6d_to_rotvec(wrt_r0_rot)
        if len(wrt_r1_rot) == 6:
            wrt_r1_rot = rot6d_to_rotvec(wrt_r1_rot)

        draw_frame(ax_wrt, data["wrt_pos_r0"][idx], wrt_r0_rot, label="R0 wrt R1")
        draw_frame(ax_wrt, data["wrt_pos_r1"][idx], wrt_r1_rot, label="R1 wrt R0")

        ax_wrt.scatter(*data["wrt_pos_r0"][0], c="blue", s=40, marker="^", alpha=0.5)
        ax_wrt.scatter(*data["wrt_pos_r1"][0], c="red", s=40, marker="^", alpha=0.5)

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
        if has_cam0:
            im0_handle.set_data(data["cam0"][idx])
        if has_cam1:
            im1_handle.set_data(data["cam1"][idx])
        draw_3d_abs(idx)
        draw_3d_wrt(idx)
        fig.suptitle(f"Episode {episode_id} — Step {idx}/{n_steps-1}", fontsize=13)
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


def rot6d_to_rotvec(rot6d):
    """Convert 6D rotation representation to rotation vector."""
    a1 = rot6d[:3]
    a2 = rot6d[3:6]
    # Gram-Schmidt
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + 1e-8)
    b3 = np.cross(b1, b2)
    R = np.stack([b1, b2, b3], axis=-1)
    return st.Rotation.from_matrix(R).as_rotvec()


def list_episodes(data_dir):
    """List available episodes in the data directory."""
    obs_dir = os.path.join(data_dir, "obs")
    if not os.path.exists(obs_dir):
        print(f"No obs directory found in {data_dir}")
        return []
    episodes = sorted(
        [d for d in os.listdir(obs_dir) if os.path.isdir(os.path.join(obs_dir, d))],
        key=lambda x: int(x),
    )
    for ep in episodes:
        n_files = len(glob.glob(os.path.join(obs_dir, ep, "*.npy")))
        print(f"  Episode {ep}: {n_files} iterations")
    return episodes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize bimanual inference data")
    parser.add_argument("-d", "--data_dir", required=True, help="Path to experiment directory")
    parser.add_argument("-e", "--episode", type=int, default=None, help="Episode ID to visualize (default: latest)")
    args = parser.parse_args()

    print(f"Data directory: {args.data_dir}")
    episodes = list_episodes(args.data_dir)

    if args.episode is not None:
        visualize_episode(args.data_dir, args.episode)
    elif len(episodes) > 0:
        print(f"\nVisualizing latest episode: {episodes[-1]}")
        visualize_episode(args.data_dir, int(episodes[-1]))
    else:
        print("No episodes found. Run inference first to generate data.")
