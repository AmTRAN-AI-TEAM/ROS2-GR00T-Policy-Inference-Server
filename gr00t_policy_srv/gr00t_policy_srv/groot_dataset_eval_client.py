import argparse
from copy import deepcopy
import os
from pathlib import Path
import time
from typing import Any

from cv_bridge import CvBridge


def _matplotlib_config_dir() -> str:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if parent.name == "ROS2-GR00T-Policy-Inference-Server":
            path = parent / "eval_outputs" / ".matplotlib"
            try:
                path.mkdir(parents=True, exist_ok=True)
                return str(path)
            except OSError:
                break
    fallback = Path("/tmp/gr00t_policy_srv_matplotlib")
    fallback.mkdir(parents=True, exist_ok=True)
    return str(fallback)


os.environ.setdefault("MPLCONFIGDIR", _matplotlib_config_dir())
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import rclpy
from rclpy.node import Node

from gr00t_policy_interfaces.srv import GrootGetSpec, GrootInfer
from gr00t_policy_srv.groot_runner import configure_gr00t_import_path


class GrootDatasetEvalClient(Node):
    def __init__(self, infer_service: str, spec_service: str, timeout_sec: float):
        super().__init__("groot_dataset_eval_client")
        self.bridge = CvBridge()
        self.timeout_sec = timeout_sec
        self.infer_cli = self.create_client(GrootInfer, infer_service)
        self.spec_cli = self.create_client(GrootGetSpec, spec_service)

        while not self.spec_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for groot_get_spec service...")
        while not self.infer_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for groot_infer service...")

    def get_spec(self):
        req = GrootGetSpec.Request()
        req.include_details = True
        future = self.spec_cli.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.timeout_sec)
        if future.result() is None:
            raise RuntimeError("groot_get_spec call timed out or failed")
        return future.result()

    def infer(self, request: GrootInfer.Request):
        future = self.infer_cli.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.timeout_sec)
        if future.result() is None:
            raise RuntimeError("groot_infer call timed out or failed")
        return future.result()

    def build_request_from_step(
        self,
        data_point: Any,
        video_keys: list[str],
        state_keys: list[str],
        reset_episode: bool,
        action_horizon: int,
    ) -> GrootInfer.Request:
        req = GrootInfer.Request()
        req.instruction = str(data_point.text)
        req.reset_episode = bool(reset_episode)
        req.action_horizon = max(int(action_horizon), 0)

        for key in video_keys:
            if key not in data_point.images:
                raise KeyError(f"Dataset step has no video key '{key}'")
            for frame in iter_rgb_frames(data_point.images[key]):
                req.video_keys.append(key)
                req.video_images.append(self.bridge.cv2_to_imgmsg(frame, encoding="rgb8"))

        for key in state_keys:
            if key not in data_point.states:
                raise KeyError(f"Dataset step has no state key '{key}'")
            arr = np.asarray(data_point.states[key], dtype=np.float32)
            req.state_keys.append(key)
            req.state_dims.append(int(arr.size))
            req.state_values.extend(arr.reshape(-1).astype(np.float32).tolist())

        return req


def iter_rgb_frames(value: Any) -> list[np.ndarray]:
    if isinstance(value, (list, tuple)):
        frames = [np.asarray(frame) for frame in value]
    else:
        arr = np.asarray(value)
        if arr.ndim == 4:
            frames = [arr[index] for index in range(arr.shape[0])]
        elif arr.ndim == 3:
            frames = [arr]
        else:
            raise ValueError(f"Video data must be a frame or frame stack, got shape {arr.shape}")

    return [to_hwc_rgb(frame) for frame in frames]


def to_hwc_rgb(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.ndim != 3:
        raise ValueError(f"Video frame must be HWC or CHW RGB, got shape {arr.shape}")

    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    elif arr.shape[-1] == 3:
        pass
    elif arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"Video frame must have 3 RGB channels, got shape {arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and np.nanmax(arr) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(arr)


def resolve_embodiment_tag(value: str):
    from gr00t.data.embodiment_tags import EmbodimentTag

    if value in EmbodimentTag.__members__:
        return EmbodimentTag[value]
    return EmbodimentTag(value)


def modality_configs_from_spec(spec):
    from gr00t.data.types import ModalityConfig

    video_horizon = max(int(spec.video_horizon), 1)
    state_horizon = max(int(spec.state_horizon), 1)
    language_horizon = max(int(spec.language_horizon), 1)
    action_horizon = max(int(spec.action_horizon), 1)

    return {
        "video": ModalityConfig(
            delta_indices=list(range(video_horizon)),
            modality_keys=list(spec.video_keys),
        ),
        "state": ModalityConfig(
            delta_indices=list(range(state_horizon)),
            modality_keys=list(spec.state_keys),
        ),
        "action": ModalityConfig(
            delta_indices=list(range(action_horizon)),
            modality_keys=list(spec.action_keys),
        ),
        "language": ModalityConfig(
            delta_indices=list(range(language_horizon)),
            modality_keys=list(spec.language_keys),
        ),
    }


def unflatten_action_response(result) -> dict[str, np.ndarray]:
    if not result.success:
        raise RuntimeError(result.message)

    values = np.asarray(result.action_values, dtype=np.float32)
    horizon = int(result.action_horizon)
    offset = 0
    action_by_key: dict[str, np.ndarray] = {}

    for key, dim in zip(result.action_keys, result.action_dims):
        count = horizon * int(dim)
        end = offset + count
        if end > values.size:
            raise ValueError(
                f"Action response for '{key}' needs {count} values, "
                f"but only {values.size - offset} remain"
            )
        action_by_key[str(key)] = values[offset:end].reshape(horizon, int(dim))
        offset = end

    if offset != values.size:
        raise ValueError(
            f"Action response consumed {offset} values, but received {values.size}"
        )

    return action_by_key


def append_action_chunk(
    pred_action_across_time: list[np.ndarray],
    action_by_key: dict[str, np.ndarray],
    action_keys: list[str],
    action_horizon: int,
) -> None:
    response_horizon = min(arr.shape[0] for arr in action_by_key.values())
    if response_horizon < action_horizon:
        raise ValueError(
            f"Server returned action horizon {response_horizon}, "
            f"but requested evaluation horizon is {action_horizon}"
        )

    for step in range(action_horizon):
        pred_action_across_time.append(
            np.concatenate(
                [np.atleast_1d(action_by_key[key][step]) for key in action_keys],
                axis=0,
            )
        )


def extract_state_or_action(traj, columns: list[str]) -> np.ndarray:
    arrays_by_column = {}
    for column in columns:
        arrays_by_column[column] = np.vstack([np.asarray(arr) for arr in traj[column]])
    return np.concatenate([arrays_by_column[column] for column in columns], axis=-1)


def plot_trajectory_results(
    state_joints_across_time: np.ndarray,
    gt_action_across_time: np.ndarray,
    pred_action_across_time: np.ndarray,
    traj_id: int,
    state_keys: list[str],
    action_keys: list[str],
    action_horizon: int,
    save_plot_path: Path,
) -> None:
    actual_steps = len(gt_action_across_time)
    action_dim = gt_action_across_time.shape[1]

    fig, axes = plt.subplots(nrows=action_dim, ncols=1, figsize=(8, 4 * action_dim))
    if action_dim == 1:
        axes = [axes]

    fig.suptitle(
        f"ROS2 Trajectory {traj_id} - State: {', '.join(state_keys)} | "
        f"Action: {', '.join(action_keys)}",
        fontsize=16,
        color="blue",
    )

    for action_idx, ax in enumerate(axes):
        if state_joints_across_time.shape == gt_action_across_time.shape:
            ax.plot(state_joints_across_time[:, action_idx], label="state joints")
        ax.plot(gt_action_across_time[:, action_idx], label="gt action")
        ax.plot(pred_action_across_time[:, action_idx], label="pred action")

        for marker_step in range(0, actual_steps, action_horizon):
            if marker_step == 0:
                ax.plot(
                    marker_step,
                    gt_action_across_time[marker_step, action_idx],
                    "ro",
                    label="inference point",
                )
            else:
                ax.plot(marker_step, gt_action_across_time[marker_step, action_idx], "ro")

        ax.set_title(f"Action {action_idx}")
        ax.legend()

    plt.tight_layout()
    save_plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_plot_path)
    plt.close()


def evaluate_predictions(
    state_keys: list[str],
    action_keys: list[str],
    pred_action_across_time: np.ndarray,
    traj,
    traj_id: int,
    actual_steps: int,
    action_horizon: int,
    save_plot_path: Path,
) -> tuple[float, float]:
    state_joints_across_time = extract_state_or_action(
        traj,
        [f"state.{key}" for key in state_keys],
    )
    gt_action_across_time = extract_state_or_action(
        traj,
        [f"action.{key}" for key in action_keys],
    )[:actual_steps]
    pred_action_across_time = np.asarray(pred_action_across_time, dtype=np.float32)[:actual_steps]

    if gt_action_across_time.shape != pred_action_across_time.shape:
        raise ValueError(
            f"gt_action shape {gt_action_across_time.shape} != "
            f"pred_action shape {pred_action_across_time.shape}"
        )

    mse = float(np.mean((gt_action_across_time - pred_action_across_time) ** 2))
    mae = float(np.mean(np.abs(gt_action_across_time - pred_action_across_time)))

    plot_trajectory_results(
        state_joints_across_time=state_joints_across_time,
        gt_action_across_time=gt_action_across_time,
        pred_action_across_time=pred_action_across_time,
        traj_id=traj_id,
        state_keys=state_keys,
        action_keys=action_keys,
        action_horizon=action_horizon,
        save_plot_path=save_plot_path,
    )

    return mse, mae


def run_single_trajectory(
    client: GrootDatasetEvalClient,
    loader,
    traj_id: int,
    embodiment_tag,
    action_horizon: int,
    steps: int,
    save_plot_dir: Path,
    reset_episode_first: bool,
) -> tuple[float, float, Path]:
    from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data

    traj = loader[traj_id]
    actual_steps = min(int(steps), len(traj))
    state_keys = list(loader.modality_configs["state"].modality_keys)
    action_keys = list(loader.modality_configs["action"].modality_keys)
    video_keys = list(loader.modality_configs["video"].modality_keys)

    obs_configs = deepcopy(loader.modality_configs)
    obs_configs.pop("action")

    pred_action_across_time: list[np.ndarray] = []
    step_counts = list(range(0, actual_steps, action_horizon))

    for request_index, step_count in enumerate(step_counts):
        data_point = extract_step_data(
            traj,
            step_count,
            obs_configs,
            embodiment_tag,
            allow_padding=False,
        )
        request = client.build_request_from_step(
            data_point=data_point,
            video_keys=video_keys,
            state_keys=state_keys,
            reset_episode=reset_episode_first and request_index == 0,
            action_horizon=action_horizon,
        )
        result = client.infer(request)
        action_by_key = unflatten_action_response(result)
        append_action_chunk(
            pred_action_across_time=pred_action_across_time,
            action_by_key=action_by_key,
            action_keys=action_keys,
            action_horizon=action_horizon,
        )

    save_plot_path = save_plot_dir / f"traj_{traj_id}_ros2_dataset_eval.jpeg"
    mse, mae = evaluate_predictions(
        state_keys=state_keys,
        action_keys=action_keys,
        pred_action_across_time=np.asarray(pred_action_across_time, dtype=np.float32),
        traj=traj,
        traj_id=traj_id,
        actual_steps=actual_steps,
        action_horizon=action_horizon,
        save_plot_path=save_plot_path,
    )
    return mse, mae, save_plot_path


def default_output_dir() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if parent.name == "ROS2-GR00T-Policy-Inference-Server":
            return parent / "eval_outputs"
    return Path.cwd() / "eval_outputs"


def resolve_path(path: str) -> Path:
    return Path(path).expanduser().resolve()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate GR00T ROS2 inference service with a LeRobot dataset"
    )
    parser.add_argument("--infer-service", default="groot_infer")
    parser.add_argument("--spec-service", default="groot_get_spec")
    parser.add_argument("--gr00t-repo-path", default="/home/robertlo/Isaac-GR00T")
    parser.add_argument("--dataset-path", default="/home/robertlo/Isaac-GR00T/demo_data/gr1.PickNPlace")
    parser.add_argument("--embodiment-tag", default="GR1")
    parser.add_argument("--traj-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--action-horizon", type=int, default=8)
    parser.add_argument("--video-backend", default="torchcodec")
    parser.add_argument("--timeout-sec", type=float, default=300.0)
    parser.add_argument("--save-plot-dir", default=None)
    parser.add_argument("--reset-episode-first", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    configure_gr00t_import_path(args.gr00t_repo_path)

    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader

    save_plot_dir = (
        resolve_path(args.save_plot_dir)
        if args.save_plot_dir
        else default_output_dir()
    )
    embodiment_tag = resolve_embodiment_tag(args.embodiment_tag)

    rclpy.init()
    client = GrootDatasetEvalClient(args.infer_service, args.spec_service, args.timeout_sec)
    try:
        spec = client.get_spec()
        if not spec.success:
            raise RuntimeError(spec.message)

        print("\n====== GR00T ROS2 DATASET EVAL ======")
        print("server model_path:", spec.model_path)
        print("server embodiment_tag:", spec.embodiment_tag)
        print("dataset_path:", resolve_path(args.dataset_path))
        print("traj_ids:", args.traj_ids)
        print("eval action_horizon:", args.action_horizon)
        print("server action_horizon:", spec.action_horizon)
        print("save_plot_dir:", save_plot_dir)

        modality_configs = modality_configs_from_spec(spec)
        dataset_load_start = time.time()
        dataset = LeRobotEpisodeLoader(
            dataset_path=resolve_path(args.dataset_path),
            modality_configs=modality_configs,
            video_backend=args.video_backend,
            video_backend_kwargs=None,
        )
        print(f"dataset length: {len(dataset)}")
        print(f"dataset load time: {time.time() - dataset_load_start:.4f}s")

        all_mse = []
        all_mae = []
        for traj_id in args.traj_ids:
            if traj_id >= len(dataset):
                print(f"Skipping traj_id {traj_id}: dataset only has {len(dataset)} trajectories")
                continue

            print(f"\n--- Evaluating traj_id={traj_id} ---")
            mse, mae, plot_path = run_single_trajectory(
                client=client,
                loader=dataset,
                traj_id=traj_id,
                embodiment_tag=embodiment_tag,
                action_horizon=args.action_horizon,
                steps=args.steps,
                save_plot_dir=save_plot_dir,
                reset_episode_first=args.reset_episode_first,
            )
            print(f"MSE: {mse:.8f}")
            print(f"MAE: {mae:.8f}")
            print(f"Saved plot: {plot_path}")
            all_mse.append(mse)
            all_mae.append(mae)

        if all_mse:
            print("\n====== SUMMARY ======")
            print(f"Average MSE: {float(np.mean(all_mse)):.8f}")
            print(f"Average MAE: {float(np.mean(all_mae)):.8f}")
    finally:
        client.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
