"""
Visualize EEF coordinate frames from saved obs .npy file.
Usage: python scripts/visualize_eef_frames.py data/experiments/DATE/obs/8/0.npy
"""
import sys
import numpy as np
import scipy.spatial.transform as st
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def main():
    npy_path = sys.argv[1]
    # Note: allow_pickle=True is required here because the obs data was saved
    # with allow_pickle=True in eval_arx5.py (contains dicts and nested arrays).
    # This is safe as we are only loading our own locally-generated files.
    data = np.load(npy_path, allow_pickle=True).item()
    obs = data["obs"]
    tx_robot1_robot0 = data["tx_robot1_robot0"]
    tx_r0_r1 = np.linalg.inv(tx_robot1_robot0)

    print("=== Raw EEF data ===")
    for rid in range(2):
        pos = obs[f"robot{rid}_eef_pos"][-1]
        rot = obs[f"robot{rid}_eef_rot_axis_angle"][-1]
        print(f"robot{rid} pos: {pos}")
        print(f"robot{rid} rot_axis_angle: {rot}")
        rot_mat = st.Rotation.from_rotvec(rot).as_matrix()
        print(f"robot{rid} rot_matrix:\n{rot_mat}")
        print()

    # Collect EEF data in robot0 base frame
    eef_list = []
    for rid in range(2):
        pos = obs[f"robot{rid}_eef_pos"][-1].copy()
        rot_vec = obs[f"robot{rid}_eef_rot_axis_angle"][-1].copy()
        rot_mat = st.Rotation.from_rotvec(rot_vec).as_matrix()
        if rid == 1:
            pos = tx_r0_r1[:3, :3] @ pos + tx_r0_r1[:3, 3]
            rot_mat = tx_r0_r1[:3, :3] @ rot_mat
        eef_list.append((pos, rot_mat))

    # Robot base origins in robot0 frame
    base0 = np.array([0, 0, 0])
    base1 = tx_r0_r1[:3, 3]

    print("=== In robot0 base frame ===")
    for rid, (pos, rot_mat) in enumerate(eef_list):
        print(f"robot{rid} pos: {pos}")
        print(f"robot{rid} X-axis (red):  {rot_mat[:, 0]}")
        print(f"robot{rid} Y-axis (green): {rot_mat[:, 1]}")
        print(f"robot{rid} Z-axis (blue):  {rot_mat[:, 2]}")
        print()

    # 3D plot
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    axis_len = 0.08
    colors = ['red', 'green', 'blue']
    axis_labels = ['X', 'Y', 'Z']
    robot_colors = ['darkorange', 'dodgerblue']
    robot_labels = ['robot0 (right)', 'robot1 (left)']

    for rid, (pos, rot_mat) in enumerate(eef_list):
        # Draw EEF origin
        ax.scatter(*pos, s=80, c=robot_colors[rid], zorder=5)
        ax.text(pos[0], pos[1], pos[2] + 0.02, robot_labels[rid],
                fontsize=11, fontweight='bold', color=robot_colors[rid])
        # Draw coordinate axes
        for ci in range(3):
            ax.quiver(pos[0], pos[1], pos[2],
                      axis_len * rot_mat[0, ci],
                      axis_len * rot_mat[1, ci],
                      axis_len * rot_mat[2, ci],
                      color=colors[ci], linewidth=3, arrow_length_ratio=0.15)
            axis_end = pos + axis_len * rot_mat[:, ci]
            ax.text(axis_end[0], axis_end[1], axis_end[2],
                    f' {axis_labels[ci]}', color=colors[ci], fontsize=10, fontweight='bold')

    # Draw base origins
    ax.scatter(*base0, s=100, c='black', marker='+', linewidths=3)
    ax.text(base0[0], base0[1], base0[2] - 0.02, 'base0', fontsize=10, color='black')
    ax.scatter(*base1, s=100, c='gray', marker='x', linewidths=3)
    ax.text(base1[0], base1[1], base1[2] - 0.02, 'base1', fontsize=10, color='gray')

    # Draw line between bases
    ax.plot([base0[0], base1[0]], [base0[1], base1[1]], [base0[2], base1[2]],
            'k--', alpha=0.3, linewidth=1)

    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_zlabel('Z (m)', fontsize=12)
    ax.set_title('EEF Coordinate Frames in robot0 Base Frame\n(Red=X, Green=Y, Blue=Z)', fontsize=14)

    # Set equal aspect ratio
    all_pts = np.array([eef_list[0][0], eef_list[1][0], base0, base1])
    center = all_pts.mean(axis=0)
    max_range = (all_pts.max(axis=0) - all_pts.min(axis=0)).max() / 2 * 1.3
    ax.set_xlim(center[0] - max_range, center[0] + max_range)
    ax.set_ylim(center[1] - max_range, center[1] + max_range)
    ax.set_zlim(center[2] - max_range, center[2] + max_range)

    # Save and show
    save_path = npy_path.replace('.npy', '_eef_3d.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved to {save_path}")
    plt.show()


if __name__ == "__main__":
    main()
