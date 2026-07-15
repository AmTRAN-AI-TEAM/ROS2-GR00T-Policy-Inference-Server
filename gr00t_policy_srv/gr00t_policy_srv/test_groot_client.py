import argparse

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node

from gr00t_policy_interfaces.srv import GrootGetSpec, GrootInfer


def parse_state_override(raw: str) -> tuple[str, np.ndarray]:
    if "=" not in raw:
        raise ValueError("--state must use KEY=v1,v2,...")
    key, values = raw.split("=", 1)
    parsed = [float(item) for item in values.split(",") if item.strip()]
    return key, np.asarray(parsed, dtype=np.float32)


class GrootTestClient(Node):
    def __init__(self, infer_service: str, spec_service: str, timeout_sec: float):
        super().__init__("groot_test_client")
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

    def infer(self, request):
        future = self.infer_cli.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.timeout_sec)
        if future.result() is None:
            raise RuntimeError("groot_infer call timed out or failed")
        return future.result()

    def build_random_request(self, spec, args):
        req = GrootInfer.Request()
        req.instruction = args.instruction
        req.reset_episode = args.reset_episode
        req.action_horizon = max(int(args.action_horizon), 0)

        for key in spec.video_keys:
            image = np.random.randint(
                0,
                255,
                (args.image_height, args.image_width, 3),
                dtype=np.uint8,
            )
            req.video_keys.append(key)
            req.video_images.append(self.bridge.cv2_to_imgmsg(image, encoding="rgb8"))

        overrides = dict(parse_state_override(item) for item in args.state)
        state_horizon = max(int(spec.state_horizon), 1)
        state_dims = list(spec.state_dims)

        for index, key in enumerate(spec.state_keys):
            base_dim = state_dims[index] if index < len(state_dims) and state_dims[index] > 0 else args.default_state_dim
            expected_count = state_horizon * base_dim
            if key in overrides:
                values = overrides[key]
                if values.size == base_dim and state_horizon > 1:
                    values = np.tile(values, state_horizon)
                if values.size != expected_count:
                    raise ValueError(
                        f"State override '{key}' has {values.size} values, expected {expected_count}"
                    )
            else:
                values = np.zeros(expected_count, dtype=np.float32)

            req.state_keys.append(key)
            req.state_dims.append(int(values.size))
            req.state_values.extend(values.astype(np.float32).tolist())

        return req


def print_spec(spec) -> None:
    print("\n====== GR00T SPEC ======")
    print("success:", spec.success)
    print("message:", spec.message)
    print("model_path:", spec.model_path)
    print("embodiment_tag:", spec.embodiment_tag)
    print("video_keys:", list(spec.video_keys), "horizon:", spec.video_horizon)
    print("state_keys:", list(spec.state_keys), "horizon:", spec.state_horizon, "dims:", list(spec.state_dims))
    print("language_keys:", list(spec.language_keys), "horizon:", spec.language_horizon)
    print("action_keys:", list(spec.action_keys), "horizon:", spec.action_horizon, "dims:", list(spec.action_dims))


def print_action(result) -> None:
    print("\n====== GR00T INFER RESULT ======")
    print("success:", result.success)
    print("message:", result.message)
    if not result.success:
        return

    values = np.asarray(result.action_values, dtype=np.float32)
    action_modes = list(getattr(result, "action_modes", []))
    offset = 0
    for index, (key, dim) in enumerate(zip(result.action_keys, result.action_dims)):
        mode = action_modes[index] if index < len(action_modes) else "UNKNOWN"
        count = int(result.action_horizon) * int(dim)
        action = values[offset : offset + count].reshape(int(result.action_horizon), int(dim))
        print(f"{key}: mode={mode}, shape={action.shape}")
        print(action)
        offset += count


def parse_args():
    parser = argparse.ArgumentParser(description="Mock client for GR00T ROS2 inference service")
    parser.add_argument("--infer-service", default="groot_infer")
    parser.add_argument("--spec-service", default="groot_get_spec")
    parser.add_argument("--instruction", default="Pick up the object.")
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=256)
    parser.add_argument("--default-state-dim", type=int, default=1)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--reset-episode", action="store_true")
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=0,
        help="Requested action horizon for this inference. 0 uses the server default.",
    )
    parser.add_argument(
        "--state",
        action="append",
        default=[],
        help="Override one state key with KEY=v1,v2,... . May be repeated.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rclpy.init()
    client = GrootTestClient(args.infer_service, args.spec_service, args.timeout_sec)
    try:
        spec = client.get_spec()
        print_spec(spec)
        if not spec.success:
            return

        req = client.build_random_request(spec, args)
        result = client.infer(req)
        print_action(result)
    finally:
        client.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
