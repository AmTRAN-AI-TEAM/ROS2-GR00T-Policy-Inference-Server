import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node

from gr00t_policy_interfaces.srv import GrootGetSpec, GrootInfer
from gr00t_policy_srv.groot_runner import GrootPolicyRunner


class GrootServiceNode(Node):
    def __init__(self):
        super().__init__("groot_service_node")
        self.bridge = CvBridge()

        self.declare_parameter("model_path", "")
        self.declare_parameter("embodiment_tag", "NEW_EMBODIMENT")
        self.declare_parameter("device", "cuda")
        self.declare_parameter("inference_mode", "pytorch")
        self.declare_parameter("trt_engine_path", "")
        self.declare_parameter("compile_model", False)
        self.declare_parameter("strict", True)
        self.declare_parameter("seed", -1)
        self.declare_parameter("gr00t_repo_path", "")
        self.declare_parameter("action_horizon", 0)

        self.runner = self._load_runner_from_parameters()

        self.infer_srv = self.create_service(GrootInfer, "groot_infer", self.handle_infer)
        self.spec_srv = self.create_service(GrootGetSpec, "groot_get_spec", self.handle_get_spec)

        spec = self.runner.get_spec()
        self.get_logger().info(
            "GR00T service ready. "
            f"embodiment={spec['embodiment_tag']}, "
            f"video_keys={spec['video_keys']}, "
            f"state_keys={spec['state_keys']}, "
            f"action_keys={spec['action_keys']}, "
            f"action_horizon={spec['action_horizon']}"
        )

    def _load_runner_from_parameters(self) -> GrootPolicyRunner:
        model_path = str(self.get_parameter("model_path").value)
        if not model_path:
            raise RuntimeError("ROS parameter 'model_path' is required")

        trt_engine_path = str(self.get_parameter("trt_engine_path").value)
        gr00t_repo_path = str(self.get_parameter("gr00t_repo_path").value)
        seed_value = int(self.get_parameter("seed").value)
        seed = seed_value if seed_value >= 0 else None

        self.get_logger().info(f"Loading GR00T model from: {model_path}")
        return GrootPolicyRunner(
            model_path=model_path,
            embodiment_tag=str(self.get_parameter("embodiment_tag").value),
            device=str(self.get_parameter("device").value),
            inference_mode=str(self.get_parameter("inference_mode").value),
            trt_engine_path=trt_engine_path or None,
            compile_model=bool(self.get_parameter("compile_model").value),
            strict=bool(self.get_parameter("strict").value),
            seed=seed,
            gr00t_repo_path=gr00t_repo_path or None,
            action_horizon=int(self.get_parameter("action_horizon").value),
        )

    def _request_to_video_pool(self, request: GrootInfer.Request) -> dict[str, list[np.ndarray]]:
        if len(request.video_keys) != len(request.video_images):
            raise ValueError(
                f"video_keys length {len(request.video_keys)} != video_images length {len(request.video_images)}"
            )

        video_pool: dict[str, list[np.ndarray]] = {}
        for key, image_msg in zip(request.video_keys, request.video_images):
            if not image_msg.data:
                continue
            image = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding="rgb8")
            image = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
            video_pool.setdefault(key, []).append(image)
        return video_pool

    @staticmethod
    def _request_to_state_pool(request: GrootInfer.Request) -> dict[str, np.ndarray]:
        if len(request.state_keys) != len(request.state_dims):
            raise ValueError(
                f"state_keys length {len(request.state_keys)} != state_dims length {len(request.state_dims)}"
            )

        state_values = np.asarray(request.state_values, dtype=np.float32)
        state_pool: dict[str, np.ndarray] = {}
        offset = 0
        for key, count in zip(request.state_keys, request.state_dims):
            if count < 0:
                raise ValueError(f"state_dims for key '{key}' must be non-negative")
            end = offset + int(count)
            state_pool[key] = np.ascontiguousarray(state_values[offset:end], dtype=np.float32)
            offset = end

        if offset != len(state_values):
            raise ValueError(
                f"state_dims consume {offset} values, but request has {len(state_values)} state_values"
            )
        return state_pool

    def handle_get_spec(self, request, response):
        try:
            spec = self.runner.get_spec()
            response.success = True
            response.message = "ok"
            response.model_path = spec["model_path"]
            response.embodiment_tag = spec["embodiment_tag"]
            response.video_keys = spec["video_keys"]
            response.video_horizon = spec["video_horizon"]
            response.state_keys = spec["state_keys"]
            response.state_horizon = spec["state_horizon"]
            response.state_dims = spec["state_dims"]
            response.language_keys = spec["language_keys"]
            response.language_horizon = spec["language_horizon"]
            response.action_keys = spec["action_keys"]
            response.action_horizon = spec["action_horizon"]
            response.action_dims = spec["action_dims"]
            return response
        except Exception as exc:
            response.success = False
            response.message = f"Failed to get spec: {exc}"
            return response

    def handle_infer(self, request, response):
        try:
            if request.reset_episode:
                self.runner.reset()

            video_pool = self._request_to_video_pool(request)
            state_pool = self._request_to_state_pool(request)
            action, _info = self.runner.infer(
                video_pool=video_pool,
                state_pool=state_pool,
                instruction=str(request.instruction),
            )
            action_keys, action_values, action_dims, action_horizon = self.runner.flatten_action(
                action,
                action_horizon=int(getattr(request, "action_horizon", 0)),
            )

            response.success = True
            response.message = "inference success"
            response.action_keys = action_keys
            response.action_modes = self.runner.get_response_action_modes(action_keys)
            response.action_values = action_values
            response.action_dims = action_dims
            response.action_horizon = action_horizon
            return response
        except Exception as exc:
            msg = f"GR00T inference failed: {exc}"
            self.get_logger().error(msg)
            response.success = False
            response.message = msg
            response.action_keys = []
            response.action_modes = []
            response.action_values = []
            response.action_dims = []
            response.action_horizon = 0
            return response


def main(args=None):
    rclpy.init(args=args)
    node = GrootServiceNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
