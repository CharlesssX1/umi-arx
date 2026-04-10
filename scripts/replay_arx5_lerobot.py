import json
import os
import sys
import time
import pathlib

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

import click
import numpy as np
import scipy.spatial.transform as st
from multiprocessing.managers import SharedMemoryManager

from modules.arx5_zmq_client import Arx5Client
from peripherals.keystroke_counter import KeystrokeCounter, KeyCode
from peripherals.spacemouse_shared_memory import Spacemouse
from utils.interpolation_util import PoseInterpolator, get_interp1d
from utils.other_util import precise_wait
from utils.pose_util import pose_to_mat, mat_to_pose


def load_lerobot_info(dataset_dir: pathlib.Path):
    info_path = dataset_dir / "meta" / "info.json"
    with info_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_episode_parquet_path(dataset_dir: pathlib.Path, replay_episode: int, info: dict):
    n_episodes = int(info["total_episodes"])
    if replay_episode < 0:
        replay_episode = n_episodes + replay_episode
    if replay_episode < 0 or replay_episode >= n_episodes:
        raise ValueError(
            f"Replay episode {replay_episode} is out of range. "
            f"Dataset has {n_episodes} episodes."
        )

    relative_path = info["data_path"].format(
        episode_chunk=replay_episode // int(info["chunks_size"]),
        episode_index=replay_episode,
    )
    return replay_episode, n_episodes, dataset_dir / relative_path


def read_parquet_state_column(parquet_path: pathlib.Path) -> np.ndarray:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Reading LeRobot parquet episodes requires pyarrow. "
            "Please install pyarrow in the current environment first."
        ) from exc

    table = pq.read_table(str(parquet_path), columns=["observation.state"])
    state = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float64)
    if state.ndim != 2 or state.shape[1] != 14:
        raise ValueError(
            f"Unexpected observation.state shape {state.shape} in {parquet_path}."
        )
    return state


def convert_lerobot_tcp_pose_to_real_tcp(poses: np.ndarray) -> np.ndarray:
    return np.asarray(poses, dtype=np.float64).copy()


def load_episode(
    dataset_dir: pathlib.Path,
    replay_episode: int,
    swap_robots: bool = False,
):
    info = load_lerobot_info(dataset_dir)
    replay_episode, n_episodes, parquet_path = get_episode_parquet_path(
        dataset_dir, replay_episode, info
    )
    state = read_parquet_state_column(parquet_path)

    episode = {
        "episode_idx": replay_episode,
        "n_episodes": n_episodes,
        "start_idx": 0,
        "end_idx": len(state),
    }
    for robot_idx in range(2):
        base = robot_idx * 7
        pose = state[:, base : base + 6]
        gripper = state[:, base + 6]
        episode[f"robot{robot_idx}_pose"] = convert_lerobot_tcp_pose_to_real_tcp(pose)
        episode[f"robot{robot_idx}_gripper"] = gripper.astype(np.float64)

    if swap_robots:
        episode["robot0_pose"], episode["robot1_pose"] = (
            episode["robot1_pose"],
            episode["robot0_pose"],
        )
        episode["robot0_gripper"], episode["robot1_gripper"] = (
            episode["robot1_gripper"],
            episode["robot0_gripper"],
        )

    return episode, float(info["fps"])


def print_episode_stats(episode):
    print(
        f"\nEpisode {episode['episode_idx']} stats "
        f"(frames={episode['end_idx'] - episode['start_idx']}):"
    )
    for robot_idx in range(2):
        pos = episode[f"robot{robot_idx}_pose"][:, :3]
        pos_min = pos.min(axis=0)
        pos_max = pos.max(axis=0)
        pos_span = pos_max - pos_min
        print(
            f"  robot{robot_idx} tcp xyz range [m]: "
            f"x=[{pos_min[0]:.4f}, {pos_max[0]:.4f}] span={pos_span[0]:.4f}, "
            f"y=[{pos_min[1]:.4f}, {pos_max[1]:.4f}] span={pos_span[1]:.4f}, "
            f"z=[{pos_min[2]:.4f}, {pos_max[2]:.4f}] span={pos_span[2]:.4f}"
        )


def transform_pose_sequence(tx_align: np.ndarray, poses: np.ndarray) -> np.ndarray:
    pose_mats = pose_to_mat(poses)
    transformed_mats = tx_align[None, ...] @ pose_mats
    return mat_to_pose(transformed_mats)


def transform_single_pose(tx: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return mat_to_pose(tx @ pose_to_mat(pose))


def robot1_pose_in_robot0_base(
    tx_robot1_robot0: np.ndarray, robot1_local_pose: np.ndarray
) -> np.ndarray:
    return transform_single_pose(tx_robot1_robot0, robot1_local_pose)


def robot1_pose_in_robot1_base(
    tx_robot1_robot0: np.ndarray, robot1_pose_robot0_base: np.ndarray
) -> np.ndarray:
    return transform_single_pose(np.linalg.inv(tx_robot1_robot0), robot1_pose_robot0_base)


def move_clients_linear(
    clients,
    start_poses,
    start_grippers,
    target_poses,
    target_grippers,
    duration: float,
    frequency: float,
):
    if duration <= 0:
        for client, pose, gripper in zip(clients, target_poses, target_grippers):
            client.set_tcp_pose(pose, float(gripper))
        return

    t_samples = np.array([0.0, duration], dtype=np.float64)
    pose_interps = [
        PoseInterpolator(t_samples, np.stack([start_pose, target_pose], axis=0))
        for start_pose, target_pose in zip(start_poses, target_poses)
    ]
    grip_interps = [
        get_interp1d(t_samples, np.array([[start_grip], [target_grip]], dtype=np.float64))
        for start_grip, target_grip in zip(start_grippers, target_grippers)
    ]

    step_count = max(1, int(np.ceil(duration * frequency)))
    t_start = time.monotonic()
    for step_idx in range(step_count):
        t_now = duration * float(step_idx + 1) / float(step_count)
        for robot_idx, client in enumerate(clients):
            pose = pose_interps[robot_idx](t_now).astype(np.float64)
            grip = float(grip_interps[robot_idx](t_now)[0])
            client.set_tcp_pose(pose, grip)
        precise_wait(t_start + t_now, time_func=time.monotonic)


def get_current_robot_targets(clients):
    poses = []
    grippers = []
    for client in clients:
        client.get_state()
        poses.append(client.tcp_pose.copy())
        grippers.append(float(client.gripper_pos))
    return np.stack(poses), np.asarray(grippers, dtype=np.float64)


def prepare_replay_trajectory(
    episode,
    tx_align,
    data_frequency: float,
    replay_frequency: float,
    playback_rate: float,
):
    if playback_rate <= 0:
        raise ValueError("playback_rate must be positive.")
    n_data_samples = len(episode["robot0_pose"])
    if n_data_samples <= 1:
        raise ValueError("Episode is too short to replay.")

    data_timestamps = np.arange(n_data_samples, dtype=np.float64) / data_frequency
    exec_dt = playback_rate / replay_frequency
    exec_step_count = max(1, int(np.floor(data_timestamps[-1] / exec_dt)) + 1)
    exec_timestamps = np.arange(exec_step_count, dtype=np.float64) * exec_dt

    aligned = {}
    for robot_idx in range(2):
        pose_interp = PoseInterpolator(data_timestamps, episode[f"robot{robot_idx}_pose"])
        grip_interp = get_interp1d(
            data_timestamps, episode[f"robot{robot_idx}_gripper"][:, None]
        )
        data_pose = pose_interp(exec_timestamps)
        real_pose = transform_pose_sequence(tx_align, data_pose)
        real_grip = grip_interp(exec_timestamps)[:, 0]
        aligned[f"robot{robot_idx}_pose"] = real_pose
        aligned[f"robot{robot_idx}_gripper"] = real_grip
    aligned["exec_timestamps"] = exec_timestamps
    aligned["data_timestamps"] = data_timestamps
    return aligned


def save_replay_log(
    output_dir: pathlib.Path,
    episode_idx: int,
    reference,
    actual_pose_log,
    actual_gripper_log,
    command_wall_times,
    anchor_tx,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"episode_{episode_idx:03d}_{timestamp_str}.npz"
    np.savez_compressed(
        output_path,
        exec_timestamps=reference["exec_timestamps"],
        command_wall_times=np.asarray(command_wall_times, dtype=np.float64),
        robot0_command_pose=reference["robot0_pose"],
        robot1_command_pose=reference["robot1_pose"],
        robot0_command_gripper=reference["robot0_gripper"],
        robot1_command_gripper=reference["robot1_gripper"],
        robot0_actual_pose=np.asarray(actual_pose_log[0], dtype=np.float64),
        robot1_actual_pose=np.asarray(actual_pose_log[1], dtype=np.float64),
        robot0_actual_gripper=np.asarray(actual_gripper_log[0], dtype=np.float64),
        robot1_actual_gripper=np.asarray(actual_gripper_log[1], dtype=np.float64),
        anchor_tx=anchor_tx,
    )
    print(f"Replay log saved to {output_path}")


@click.command()
@click.option(
    "--dataset",
    "-i",
    "dataset_dir",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path),
    help="Path to the LeRobot dataset directory.",
)
@click.option("--episode", "-e", "replay_episode", default=0, type=int)
@click.option(
    "--output",
    "-o",
    "output_dir",
    default=pathlib.Path("data/replay_validation_lerobot"),
    type=click.Path(file_okay=False, path_type=pathlib.Path),
    help="Directory to save replay logs.",
)
@click.option("--robot-ip", default="127.0.0.1")
@click.option("--robot0-port", default=8765, type=int)
@click.option("--robot1-port", default=8764, type=int)
@click.option("--replay-frequency", default=20.0, type=float)
@click.option(
    "--data-frequency",
    default=None,
    type=float,
    help="Override LeRobot fps from meta/info.json.",
)
@click.option("--teleop-frequency", default=20.0, type=float)
@click.option(
    "--playback-rate",
    default=1.0,
    type=float,
    help="Playback speed relative to dataset time. 1.0=normal, 0.5=slow half-speed, 2.0=double speed.",
)
@click.option(
    "--slowdown",
    default=None,
    type=float,
    help="Backward-compatible alias. slowdown=2 means playback-rate=0.5.",
)
@click.option("--align-duration", default=3.0, type=float)
@click.option("--command-latency", default=0.01, type=float)
@click.option("--cartesian-speed", default=0.4, type=float)
@click.option("--orientation-speed", default=0.8, type=float)
@click.option("--gripper-speed", default=0.02, type=float)
@click.option("--max-gripper-width", default=0.086, type=float)
@click.option(
    "--swap-robots/--no-swap-robots",
    default=False,
    help="Swap LeRobot robot0/robot1 so robot0 matches right arm and robot1 matches left arm.",
)
@click.option("--robot-base-y", default=0.542, type=float, help="robot1 base origin expressed in robot0 base frame, y translation in meters.")
@click.option(
    "--reset-home-on-start/--no-reset-home-on-start",
    default=True,
    help="Reset both ARX5 arms to home once before teleop starts.",
)
def main(
    dataset_dir,
    replay_episode,
    output_dir,
    robot_ip,
    robot0_port,
    robot1_port,
    replay_frequency,
    data_frequency,
    teleop_frequency,
    playback_rate,
    slowdown,
    align_duration,
    command_latency,
    cartesian_speed,
    orientation_speed,
    gripper_speed,
    max_gripper_width,
    swap_robots,
    robot_base_y,
    reset_home_on_start,
):
    episode, inferred_data_frequency = load_episode(
        dataset_dir, replay_episode, swap_robots=swap_robots
    )
    if data_frequency is None:
        data_frequency = inferred_data_frequency
    print(
        f"Loaded LeRobot episode {episode['episode_idx']} / {episode['n_episodes'] - 1}, "
        f"length={episode['end_idx'] - episode['start_idx']} frames, "
        f"data_frequency={data_frequency:.3f} Hz"
    )
    print("LeRobot TCP convention conversion muted for debugging.")
    print(
        f"Robot mapping: robot0_port={robot0_port} (right arm), "
        f"robot1_port={robot1_port} (left arm), swap_robots={swap_robots}, "
        f"robot_base_y={robot_base_y:.3f}"
    )
    print_episode_stats(episode)

    if slowdown is not None:
        if slowdown <= 0:
            raise ValueError("slowdown must be positive.")
        playback_rate = 1.0 / slowdown
    if playback_rate <= 0:
        raise ValueError("playback_rate must be positive.")

    tx_robot1_robot0 = np.eye(4, dtype=np.float64)
    tx_robot1_robot0[1, 3] = robot_base_y

    clients = [
        Arx5Client(robot_ip, robot0_port),
        Arx5Client(robot_ip, robot1_port),
    ]

    if reset_home_on_start:
        print("Resetting both robots to home...")
        for client in clients:
            client.reset_to_home()
        print("Reset complete.")

    print(
        "\nHuman control:\n"
        "  SpaceMouse controls the selected robot TCP.\n"
        "  Keys: 0=robot0, 1=robot1, a=both, m=align episode frame0, c=start replay,\n"
        "        e=next episode, w=prev episode, [=slower, ]=faster, q=quit.\n"
        "  SpaceMouse buttons: left close gripper, right open gripper, both reset home.\n"
    )
    print(f"Current playback_rate={playback_rate:.3f}x")

    tx_align = None
    aligned_reference = None
    control_robot_idx_list = [0]
    aligned_robot0_pose = None

    with SharedMemoryManager() as shm_manager:
        with Spacemouse(shm_manager=shm_manager, deadzone=0.1) as sm, KeystrokeCounter() as key_counter:
            while True:
                dt = 1.0 / teleop_frequency
                target_pose, gripper_target_pos = get_current_robot_targets(clients)
                t_start = time.monotonic()
                iter_idx = 0

                print(f"Teleop ready for episode {episode['episode_idx']}.")
                while True:
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_sample = t_cycle_end - command_latency

                    press_events = key_counter.get_press_events()
                    should_start_replay = False
                    should_quit = False
                    for key_stroke in press_events:
                        if key_stroke == KeyCode(char="q"):
                            should_quit = True
                            break
                        if key_stroke == KeyCode(char="0"):
                            control_robot_idx_list = [0]
                            print("Controlling robot0.")
                        elif key_stroke == KeyCode(char="1"):
                            control_robot_idx_list = [1]
                            print("Controlling robot1.")
                        elif key_stroke == KeyCode(char="a"):
                            control_robot_idx_list = [0, 1]
                            print("Controlling both robots.")
                        elif key_stroke == KeyCode(char="e"):
                            next_episode = min(episode["episode_idx"] + 1, episode["n_episodes"] - 1)
                            if next_episode != episode["episode_idx"]:
                                episode, _ = load_episode(
                                    dataset_dir, next_episode, swap_robots=swap_robots
                                )
                                tx_align = None
                                aligned_reference = None
                                print(f"Switched to episode {episode['episode_idx']}.")
                                print_episode_stats(episode)
                            break
                        elif key_stroke == KeyCode(char="w"):
                            prev_episode = max(episode["episode_idx"] - 1, 0)
                            if prev_episode != episode["episode_idx"]:
                                episode, _ = load_episode(
                                    dataset_dir, prev_episode, swap_robots=swap_robots
                                )
                                tx_align = None
                                aligned_reference = None
                                print(f"Switched to episode {episode['episode_idx']}.")
                                print_episode_stats(episode)
                            break
                        elif key_stroke == KeyCode(char="["):
                            playback_rate = max(0.1, playback_rate / 2.0)
                            tx_align = None
                            aligned_reference = None
                            print(f"Playback rate set to {playback_rate:.3f}x")
                        elif key_stroke == KeyCode(char="]"):
                            playback_rate = min(4.0, playback_rate * 2.0)
                            tx_align = None
                            aligned_reference = None
                            print(f"Playback rate set to {playback_rate:.3f}x")
                        elif key_stroke == KeyCode(char="m"):
                            current_pose, current_gripper = get_current_robot_targets(clients)
                            aligned_robot0_pose = current_pose[0].copy()
                            tx_align = pose_to_mat(aligned_robot0_pose) @ np.linalg.inv(
                                pose_to_mat(episode["robot0_pose"][0])
                            )
                            aligned_reference = prepare_replay_trajectory(
                                episode=episode,
                                tx_align=tx_align,
                                data_frequency=data_frequency,
                                replay_frequency=replay_frequency,
                                playback_rate=playback_rate,
                            )
                            target_pose = np.stack(
                                [
                                    aligned_robot0_pose,
                                    robot1_pose_in_robot1_base(
                                        tx_robot1_robot0,
                                        aligned_reference["robot1_pose"][0],
                                    ),
                                ]
                            )
                            gripper_target_pos = np.asarray(
                                [
                                    aligned_reference["robot0_gripper"][0],
                                    aligned_reference["robot1_gripper"][0],
                                ],
                                dtype=np.float64,
                            )
                            print(
                                f"Align debug | ep frame0 robot0 xyz={episode['robot0_pose'][0, :3]} "
                                f"robot1 xyz={episode['robot1_pose'][0, :3]}"
                            )
                            print(
                                f"Align debug | current robot0 xyz={current_pose[0, :3]} "
                                f"current robot1 xyz={current_pose[1, :3]}"
                            )
                            print(
                                f"Align debug | target robot0 xyz={target_pose[0, :3]} "
                                f"target robot1 xyz={target_pose[1, :3]}"
                            )
                            print("Aligning robot1 to episode frame0 relative pose...")
                            move_clients_linear(
                                clients=clients,
                                start_poses=current_pose,
                                start_grippers=current_gripper,
                                target_poses=target_pose,
                                target_grippers=gripper_target_pos,
                                duration=align_duration,
                                frequency=teleop_frequency,
                            )
                            print("Alignment finished.")
                        elif key_stroke == KeyCode(char="c"):
                            if tx_align is None or aligned_reference is None:
                                current_pose, current_gripper = get_current_robot_targets(clients)
                                aligned_robot0_pose = current_pose[0].copy()
                                tx_align = pose_to_mat(aligned_robot0_pose) @ np.linalg.inv(
                                    pose_to_mat(episode["robot0_pose"][0])
                                )
                                aligned_reference = prepare_replay_trajectory(
                                    episode=episode,
                                    tx_align=tx_align,
                                    data_frequency=data_frequency,
                                    replay_frequency=replay_frequency,
                                    playback_rate=playback_rate,
                                )
                                target_pose = np.stack(
                                    [
                                        aligned_robot0_pose,
                                        robot1_pose_in_robot1_base(
                                            tx_robot1_robot0,
                                            aligned_reference["robot1_pose"][0],
                                        ),
                                    ]
                                )
                                gripper_target_pos = np.asarray(
                                    [
                                        aligned_reference["robot0_gripper"][0],
                                        aligned_reference["robot1_gripper"][0],
                                    ],
                                    dtype=np.float64,
                                )
                                print(
                                    f"Align debug | ep frame0 robot0 xyz={episode['robot0_pose'][0, :3]} "
                                    f"robot1 xyz={episode['robot1_pose'][0, :3]}"
                                )
                                print(
                                    f"Align debug | current robot0 xyz={current_pose[0, :3]} "
                                    f"current robot1 xyz={current_pose[1, :3]}"
                                )
                                print(
                                    f"Align debug | target robot0 xyz={target_pose[0, :3]} "
                                    f"target robot1 xyz={target_pose[1, :3]}"
                                )
                                move_clients_linear(
                                    clients=clients,
                                    start_poses=current_pose,
                                    start_grippers=current_gripper,
                                    target_poses=target_pose,
                                    target_grippers=gripper_target_pos,
                                    duration=align_duration,
                                    frequency=teleop_frequency,
                                )
                            should_start_replay = True
                            break

                    if should_quit:
                        return

                    if should_start_replay:
                        break

                    precise_wait(t_sample, time_func=time.monotonic)

                    sm_state = sm.get_motion_state_transformed()
                    dpos = sm_state[:3] * (0.5 / teleop_frequency) * cartesian_speed
                    drot_xyz = sm_state[3:] * (1.5 / teleop_frequency) * orientation_speed
                    drot = st.Rotation.from_euler("xyz", drot_xyz)

                    for robot_idx in control_robot_idx_list:
                        target_pose[robot_idx, :3] += dpos
                        target_pose[robot_idx, 3:] = (
                            drot * st.Rotation.from_rotvec(target_pose[robot_idx, 3:])
                        ).as_rotvec()

                    gripper_delta = 0.0
                    if sm.is_button_pressed(0) and sm.is_button_pressed(1):
                        print("Resetting selected robots to home...")
                        for robot_idx in control_robot_idx_list:
                            clients[robot_idx].reset_to_home()
                        target_pose, gripper_target_pos = get_current_robot_targets(clients)
                        tx_align = None
                        aligned_reference = None
                    else:
                        if sm.is_button_pressed(0):
                            gripper_delta = -gripper_speed / teleop_frequency
                        elif sm.is_button_pressed(1):
                            gripper_delta = gripper_speed / teleop_frequency
                        for robot_idx in control_robot_idx_list:
                            gripper_target_pos[robot_idx] = np.clip(
                                gripper_target_pos[robot_idx] + gripper_delta,
                                0.0,
                                max_gripper_width,
                            )
                        for robot_idx in range(2):
                            clients[robot_idx].set_tcp_pose(
                                target_pose[robot_idx],
                                float(gripper_target_pos[robot_idx]),
                            )

                    precise_wait(t_cycle_end, time_func=time.monotonic)
                    iter_idx += 1

                print(f"Starting replay for episode {episode['episode_idx']}...")
                actual_pose_log = [[], []]
                actual_gripper_log = [[], []]
                command_wall_times = []

                replay_start = time.monotonic()
                stop_requested = False
                for step_idx, exec_t in enumerate(aligned_reference["exec_timestamps"]):
                    t_cycle_end = replay_start + exec_t
                    for robot_idx, client in enumerate(clients):
                        target_pose = aligned_reference[f"robot{robot_idx}_pose"][step_idx]
                        if robot_idx == 1:
                            target_pose = robot1_pose_in_robot1_base(
                                tx_robot1_robot0, target_pose
                            )
                        client.set_tcp_pose(
                            target_pose,
                            float(aligned_reference[f"robot{robot_idx}_gripper"][step_idx]),
                        )
                        actual_pose = client.tcp_pose.copy()
                        if robot_idx == 1:
                            actual_pose = robot1_pose_in_robot0_base(
                                tx_robot1_robot0, actual_pose
                            )
                        actual_pose_log[robot_idx].append(actual_pose)
                        actual_gripper_log[robot_idx].append(float(client.gripper_pos))
                    command_wall_times.append(time.time())

                    press_events = key_counter.get_press_events()
                    for key_stroke in press_events:
                        if key_stroke == KeyCode(char="s"):
                            print("Replay stopped by user.")
                            stop_requested = True
                            break
                        if key_stroke == KeyCode(char="q"):
                            print("Replay stopped by user.")
                            save_replay_log(
                                output_dir=output_dir,
                                episode_idx=episode["episode_idx"],
                                reference=aligned_reference,
                                actual_pose_log=actual_pose_log,
                                actual_gripper_log=actual_gripper_log,
                                command_wall_times=command_wall_times,
                                anchor_tx=tx_align,
                            )
                            return
                    if stop_requested:
                        break
                    precise_wait(t_cycle_end, time_func=time.monotonic)

                save_replay_log(
                    output_dir=output_dir,
                    episode_idx=episode["episode_idx"],
                    reference=aligned_reference,
                    actual_pose_log=actual_pose_log,
                    actual_gripper_log=actual_gripper_log,
                    command_wall_times=command_wall_times,
                    anchor_tx=tx_align,
                )
                print("Replay finished. Returning to teleop mode.")


if __name__ == "__main__":
    main()
