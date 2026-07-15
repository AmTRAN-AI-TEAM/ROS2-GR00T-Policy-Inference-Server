import random
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def configure_gr00t_import_path(gr00t_repo_path: str | None = None) -> str | None:
    """Make the local GR00T repo importable when it is not installed as a package."""
    try:
        import gr00t  # noqa: F401

        return None
    except ModuleNotFoundError:
        pass

    candidates: list[str] = []
    if gr00t_repo_path:
        candidates.append(gr00t_repo_path)
    env_path = os.environ.get("GR00T_REPO_PATH")
    if env_path:
        candidates.append(env_path)
    candidates.append("~/Isaac-GR00T")

    for candidate in candidates:
        path = Path(candidate).expanduser()
        if (path / "gr00t").is_dir():
            resolved = str(path.resolve())
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
            try:
                import gr00t  # noqa: F401

                return resolved
            except ModuleNotFoundError:
                continue

    raise ModuleNotFoundError(
        "No module named 'gr00t'. Install Isaac-GR00T in the Python environment "
        "running ROS2, or pass '-p gr00t_repo_path:=/path/to/Isaac-GR00T', "
        "or set GR00T_REPO_PATH=/path/to/Isaac-GR00T."
    )


class TensorRTDiTWrapper:
    """Small TensorRT adapter for the GR00T DiT action head."""

    def __init__(self, engine_path: str, device: int = 0):
        import tensorrt as trt

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for TensorRT inference")

        self.device = device
        torch.cuda.init()
        torch.cuda.set_device(device)

        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.trt_logger)

        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())

        if self.engine is None:
            raise RuntimeError(f"Failed to load TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()

    def __call__(self, sa_embs, vl_embs, timestep, image_mask=None, backbone_attention_mask=None):
        sa_embs = sa_embs.to(f"cuda:{self.device}").contiguous()
        vl_embs = vl_embs.to(f"cuda:{self.device}").contiguous()
        timestep = timestep.to(f"cuda:{self.device}").contiguous()

        if image_mask is not None:
            image_mask = image_mask.to(f"cuda:{self.device}").contiguous()
        if backbone_attention_mask is not None:
            backbone_attention_mask = backbone_attention_mask.to(f"cuda:{self.device}").contiguous()

        self.context.set_input_shape("sa_embs", sa_embs.shape)
        self.context.set_input_shape("vl_embs", vl_embs.shape)
        self.context.set_input_shape("timestep", timestep.shape)
        if image_mask is not None:
            self.context.set_input_shape("image_mask", image_mask.shape)
        if backbone_attention_mask is not None:
            self.context.set_input_shape("backbone_attention_mask", backbone_attention_mask.shape)

        self.context.set_tensor_address("sa_embs", sa_embs.data_ptr())
        self.context.set_tensor_address("vl_embs", vl_embs.data_ptr())
        self.context.set_tensor_address("timestep", timestep.data_ptr())
        if image_mask is not None:
            self.context.set_tensor_address("image_mask", image_mask.data_ptr())
        if backbone_attention_mask is not None:
            self.context.set_tensor_address("backbone_attention_mask", backbone_attention_mask.data_ptr())

        output_shape = self.context.get_tensor_shape("output")
        output = torch.empty(tuple(output_shape), dtype=torch.bfloat16, device=f"cuda:{self.device}")
        self.context.set_tensor_address("output", output.data_ptr())

        ok = self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT inference failed")
        return output


def replace_dit_with_tensorrt(policy: Any, trt_engine_path: str, device: int = 0) -> None:
    trt_dit = TensorRTDiTWrapper(trt_engine_path, device=device)

    def trt_forward(
        hidden_states,
        encoder_hidden_states,
        timestep,
        encoder_attention_mask=None,
        return_all_hidden_states=False,
        image_mask=None,
        backbone_attention_mask=None,
    ):
        if return_all_hidden_states:
            raise RuntimeError("TensorRT wrapper only returns the final DiT output")
        return trt_dit(
            sa_embs=hidden_states,
            vl_embs=encoder_hidden_states,
            timestep=timestep,
            image_mask=image_mask,
            backbone_attention_mask=backbone_attention_mask,
        )

    policy.model.action_head.model.forward = trt_forward


class GrootPolicyRunner:
    """Runtime wrapper that keeps GR00T model logic separate from ROS2 transport."""

    def __init__(
        self,
        model_path: str,
        embodiment_tag: str,
        device: str = "cuda",
        inference_mode: str = "pytorch",
        trt_engine_path: str | None = None,
        compile_model: bool = False,
        strict: bool = True,
        seed: int | None = None,
        gr00t_repo_path: str | None = None,
        action_horizon: int | None = None,
    ):
        if seed is not None:
            set_seed(seed)

        self.gr00t_repo_path = configure_gr00t_import_path(gr00t_repo_path)

        try:
            from gr00t.data.embodiment_tags import EmbodimentTag
            from gr00t.policy.gr00t_policy import Gr00tPolicy
        except ModuleNotFoundError as exc:
            missing_name = getattr(exc, "name", str(exc))
            raise ModuleNotFoundError(
                f"Failed to import GR00T runtime dependency '{missing_name}'. "
                "Run this node with the Python environment that has GR00T dependencies "
                "installed, for example: source ~/Isaac-GR00T/.venv/bin/activate, "
                "then use 'python -m gr00t_policy_srv.groot_service_node'."
            ) from exc

        self.model_path = self._resolve_model_path(model_path)
        self.embodiment_tag = self._resolve_embodiment_tag(EmbodimentTag, embodiment_tag)
        self.device = device
        self.inference_mode = inference_mode

        self.policy = Gr00tPolicy(
            embodiment_tag=self.embodiment_tag,
            model_path=self.model_path,
            device=device,
            strict=strict,
        )

        if inference_mode == "tensorrt":
            if not trt_engine_path:
                raise ValueError("trt_engine_path is required when inference_mode=tensorrt")
            replace_dit_with_tensorrt(
                self.policy,
                str(Path(trt_engine_path).expanduser().resolve()),
                device=self._cuda_device_index(device),
            )
        elif inference_mode == "pytorch":
            if compile_model:
                self.policy.model.action_head.model.forward = torch.compile(
                    self.policy.model.action_head.model.forward,
                    mode="max-autotune",
                )
        else:
            raise ValueError("inference_mode must be 'pytorch' or 'tensorrt'")

        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.backends.cudnn.benchmark = True

        self.modality_configs = self.policy.get_modality_config()
        self.response_action_horizon = self._resolve_response_action_horizon(action_horizon)

    def _resolve_response_action_horizon(self, action_horizon: int | None) -> int | None:
        if action_horizon is None or int(action_horizon) <= 0:
            return None

        requested_horizon = int(action_horizon)
        policy_horizon = self._horizon("action")
        if requested_horizon > policy_horizon:
            raise ValueError(
                f"action_horizon must be <= policy action horizon {policy_horizon}, "
                f"got {requested_horizon}"
            )
        return requested_horizon

    def _effective_response_action_horizon(self, action_horizon: int | None = None) -> int | None:
        request_horizon = self._resolve_response_action_horizon(action_horizon)
        if request_horizon is not None:
            return request_horizon
        return self.response_action_horizon

    @staticmethod
    def _resolve_embodiment_tag(enum_cls, value: str):
        if value in enum_cls.__members__:
            return enum_cls[value]
        return enum_cls(value)

    @staticmethod
    def _resolve_model_path(model_path: str) -> str:
        raw_path = str(model_path).strip()
        expanded_path = Path(raw_path).expanduser()

        # Keep Hugging Face model IDs such as "nvidia/GR00T-N1.6-3B" intact.
        # Local paths are resolved for clearer logging and stable get_spec output.
        if expanded_path.exists() or raw_path.startswith(("/", "./", "../", "~")):
            return str(expanded_path.resolve())
        return raw_path

    @staticmethod
    def _cuda_device_index(device: str) -> int:
        if isinstance(device, str) and device.startswith("cuda:"):
            return int(device.split(":", 1)[1])
        return 0

    @staticmethod
    def _normalize_key(key: str) -> str:
        return key.strip().lower().replace("-", "_").replace(" ", "_")

    def _lookup(self, pool: dict[str, Any], key: str) -> Any:
        if key in pool:
            return pool[key]

        normalized_key = self._normalize_key(key)
        normalized_pool = {self._normalize_key(k): v for k, v in pool.items()}
        if normalized_key in normalized_pool:
            return normalized_pool[normalized_key]

        raise KeyError(f"Missing required GR00T key '{key}'. Available keys: {sorted(pool.keys())}")

    def _horizon(self, modality: str) -> int:
        return len(self.modality_configs[modality].delta_indices)

    def _response_horizon(self, modality: str) -> int:
        if modality == "action" and self.response_action_horizon is not None:
            return self.response_action_horizon
        return self._horizon(modality)

    def _dimension_for(self, modality: str, key: str) -> int:
        processor = getattr(self.policy, "processor", None)
        state_action_processor = getattr(processor, "state_action_processor", None)
        norm_params = getattr(state_action_processor, "norm_params", {})
        try:
            value = norm_params[self.embodiment_tag.value][modality][key]["dim"]
        except Exception:
            return -1
        if hasattr(value, "item"):
            return int(value.item())
        return int(value)

    def get_spec(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "embodiment_tag": self.embodiment_tag.value,
            "video_keys": list(self.modality_configs["video"].modality_keys),
            "video_horizon": self._horizon("video"),
            "state_keys": list(self.modality_configs["state"].modality_keys),
            "state_horizon": self._horizon("state"),
            "state_dims": [
                self._dimension_for("state", key)
                for key in self.modality_configs["state"].modality_keys
            ],
            "language_keys": list(self.modality_configs["language"].modality_keys),
            "language_horizon": self._horizon("language"),
            "action_keys": list(self.modality_configs["action"].modality_keys),
            "action_horizon": self._response_horizon("action"),
            "action_dims": [
                self._dimension_for("action", key)
                for key in self.modality_configs["action"].modality_keys
            ],
        }

    def get_response_action_modes(self, action_keys: list[str]) -> list[str]:
        """Return each action key's declared representation from the checkpoint config.

        This is modality_configs["action"].action_configs[i].rep (RELATIVE/DELTA/ABSOLUTE)
        as authored in the embodiment config, not the post-decode physical semantics: when
        the checkpoint's state_action_processor has use_relative_action=True, decode_action
        converts RELATIVE-rep values back to absolute physical targets before this runner
        ever sees them, so a "RELATIVE" entry here does not mean the returned action_values
        are deltas.
        """
        action_config = self.modality_configs["action"]
        action_configs = action_config.action_configs
        if action_configs is None:
            return ["ABSOLUTE" for _key in action_keys]
        mode_by_key = {
            key: cfg.rep.value.upper()
            for key, cfg in zip(action_config.modality_keys, action_configs)
        }
        return [mode_by_key.get(key, "ABSOLUTE") for key in action_keys]

    def reset(self) -> dict[str, Any]:
        return self.policy.reset({})

    @staticmethod
    def _to_hwc_rgb(image: np.ndarray, key: str) -> np.ndarray:
        arr = np.asarray(image)
        if arr.ndim != 3:
            raise ValueError(f"Video key '{key}' must be HWC or CHW RGB, got shape {arr.shape}")

        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        elif arr.shape[-1] == 3:
            pass
        elif arr.shape[0] == 3:
            arr = np.transpose(arr, (1, 2, 0))
        else:
            raise ValueError(f"Video key '{key}' must have 3 RGB channels, got shape {arr.shape}")

        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and np.nanmax(arr) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)

        return np.ascontiguousarray(arr)

    def _prepare_video(self, video_pool: dict[str, list[np.ndarray]], key: str) -> np.ndarray:
        frames = self._lookup(video_pool, key)
        if not isinstance(frames, list):
            frames = [frames]

        horizon = self._horizon("video")
        if len(frames) == 1 and horizon > 1:
            frames = frames * horizon
        if len(frames) != horizon:
            raise ValueError(
                f"Video key '{key}' needs {horizon} frame(s), got {len(frames)}. "
                "Repeat the key in video_keys to send a temporal stack."
            )

        stacked = np.stack([self._to_hwc_rgb(frame, key) for frame in frames], axis=0)
        return stacked[None, ...]

    def _prepare_state(self, state_pool: dict[str, np.ndarray], key: str) -> np.ndarray:
        raw = np.asarray(self._lookup(state_pool, key), dtype=np.float32)
        horizon = self._horizon("state")

        if raw.ndim == 1:
            if raw.size % horizon != 0:
                raise ValueError(
                    f"State key '{key}' has {raw.size} values, which cannot be reshaped "
                    f"into horizon {horizon}"
                )
            arr = raw.reshape(horizon, raw.size // horizon)
        elif raw.ndim == 2:
            arr = raw
        elif raw.ndim == 3 and raw.shape[0] == 1:
            arr = raw[0]
        else:
            raise ValueError(f"State key '{key}' must be flat, (T, D), or (1, T, D); got {raw.shape}")

        if arr.shape[0] != horizon:
            raise ValueError(f"State key '{key}' needs horizon {horizon}, got shape {arr.shape}")

        expected_dim = self._dimension_for("state", key)
        if expected_dim > 0 and arr.shape[1] != expected_dim:
            raise ValueError(
                f"State key '{key}' expects dim {expected_dim}, got dim {arr.shape[1]}"
            )

        return np.ascontiguousarray(arr[None, ...], dtype=np.float32)

    def build_observation(
        self,
        video_pool: dict[str, list[np.ndarray]],
        state_pool: dict[str, np.ndarray],
        instruction: str,
    ) -> dict[str, Any]:
        observation = {"video": {}, "state": {}, "language": {}}

        for key in self.modality_configs["video"].modality_keys:
            observation["video"][key] = self._prepare_video(video_pool, key)

        for key in self.modality_configs["state"].modality_keys:
            observation["state"][key] = self._prepare_state(state_pool, key)

        for key in self.modality_configs["language"].modality_keys:
            observation["language"][key] = [[instruction]]

        return observation

    def infer(
        self,
        video_pool: dict[str, list[np.ndarray]],
        state_pool: dict[str, np.ndarray],
        instruction: str,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        observation = self.build_observation(video_pool, state_pool, instruction)
        return self.policy.get_action(observation)

    def flatten_action(
        self, action: dict[str, Any], action_horizon: int | None = None
    ) -> tuple[list[str], list[float], list[int], int]:
        keys = [key for key in self.modality_configs["action"].modality_keys if key in action]
        if not keys:
            keys = list(action.keys())

        flat_values: list[float] = []
        dims: list[int] = []
        horizon: int | None = None
        response_action_horizon = self._effective_response_action_horizon(action_horizon)

        for key in keys:
            arr = np.asarray(action[key], dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            elif arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim != 2:
                raise ValueError(f"Action key '{key}' must have shape (B,T,D), (T,D), or (D,), got {arr.shape}")

            if response_action_horizon is not None:
                if arr.shape[0] < response_action_horizon:
                    raise ValueError(
                        f"Action key '{key}' returned horizon {arr.shape[0]}, "
                        f"cannot trim to {response_action_horizon}"
                    )
                arr = arr[:response_action_horizon]

            if horizon is None:
                horizon = int(arr.shape[0])
            elif horizon != int(arr.shape[0]):
                raise ValueError("All action keys must share the same horizon")

            dims.append(int(arr.shape[1]))
            flat_values.extend(arr.reshape(-1).astype(np.float32).tolist())

        return keys, flat_values, dims, int(horizon or 0)
