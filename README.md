# ROS2 GR00T Policy 推論伺服器

這個專案把 GR00T policy 包成 ROS2 service，讓外部機器人、模擬器或測試程式可以透過 ROS2 request 呼叫模型推論。

專案主要定位是「對外推論 API」。另外也提供一支 dataset evaluation client，可以讀取 Isaac-GR00T 的 `demo_data`，透過 ROS2 service 做推論，並輸出 GT vs prediction 圖，用來驗證 ROS2 API 的資料打包與推論結果是否合理。

## 專案位置

```text
/home/robertlo/projects/inference_ws/src/ROS2-GR00T-Policy-Inference-Server
```

## 專案結構

```text
ROS2-GR00T-Policy-Inference-Server
├── gr00t_policy_interfaces
│   ├── CMakeLists.txt
│   ├── package.xml
│   └── srv
│       ├── GrootGetSpec.srv
│       └── GrootInfer.srv
├── gr00t_policy_srv
│   ├── package.xml
│   ├── setup.py
│   ├── setup.cfg
│   ├── resource
│   │   └── gr00t_policy_srv
│   └── gr00t_policy_srv
│       ├── __init__.py
│       ├── groot_dataset_eval_client.py
│       ├── groot_runner.py
│       ├── groot_service_node.py
│       └── test_groot_client.py
├── eval_outputs
│   └── ...
└── README.md
```

## 核心檔案

| 檔案 | 說明 |
| --- | --- |
| `gr00t_policy_interfaces/srv/GrootInfer.srv` | 推論 request/response 介面。 |
| `gr00t_policy_interfaces/srv/GrootGetSpec.srv` | 查詢目前載入模型需要的 modality keys、horizon、dimension。 |
| `gr00t_policy_srv/groot_runner.py` | 載入 GR00T、整理 observation、呼叫 `policy.get_action()`、攤平 action chunk。 |
| `gr00t_policy_srv/groot_service_node.py` | ROS2 service node，提供 `/groot_infer` 和 `/groot_get_spec`。 |
| `gr00t_policy_srv/test_groot_client.py` | mock client，送隨機 RGB image 和 zero/指定 state 做 smoke test。 |
| `gr00t_policy_srv/groot_dataset_eval_client.py` | dataset 驗證 client，讀 `demo_data`，走 ROS2 service 推論，輸出 GT vs prediction 圖。 |
| `eval_outputs/` | dataset 驗證 client 預設輸出圖的位置，已加入 `.gitignore`。 |

## 執行架構

server 啟動時會載入一個 GR00T model，模型會常駐記憶體或 GPU。每次 `/groot_infer` request 送入一筆 observation：

- `video_keys` / `video_images`：RGB image，key 對應 GR00T video modality name。
- `state_keys` / `state_values` / `state_dims`：state vector，key 對應 GR00T state modality name。
- `instruction`：language instruction。

server 會將 ROS request 轉成 GR00T 需要的 nested observation：

```python
observation["video"][key]     # (1, T, H, W, 3), uint8
observation["state"][key]     # (1, T, D), float32
observation["language"][key]  # [[instruction]]
```

接著呼叫：

```python
action, info = policy.get_action(observation)
```

`policy.get_action()` 回傳的是 GR00T policy 的 action dict，例如每個 action key 對應一個 numpy array。ROS2 service 不會直接回傳 Python dict / numpy array，而是會把 action chunk 攤平成 `.srv` 可以傳輸的欄位：

```text
action_keys
action_modes
action_values
action_dims
action_horizon
```

因此真正的 `/groot_infer` response 是 flattened 傳輸格式。client 端若要使用具名 action array，需要對每個 `action_keys[i]` 從 `action_values` 取出 `action_horizon * action_dims[i]` 個數值，reshape 成：

```python
(action_horizon, action_dims[i])
```

`test_groot_client.py` 和 `groot_dataset_eval_client.py` 都有示範這個還原流程。未來 robot / simulator client 也需要做同樣的還原，再取需要的 timestep 去控制系統。

## 環境需求

執行 server 的 Python 環境必須同時能 import：

- `gr00t`
- `transformers`
- `torch`
- `rclpy`
- `cv_bridge`
- `gr00t_policy_srv`
- `gr00t_policy_interfaces`

目前實測可用的方式是使用 `~/Isaac-GR00T/.venv`：

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
source /opt/ros/humble/setup.bash
source /home/robertlo/projects/inference_ws/install/setup.bash
```

不建議直接用：

```bash
ros2 run gr00t_policy_srv groot_service_node
```

原因是目前 `ros2 run` 產生的 executable 使用的是：

```text
#!/usr/bin/python3
```

也就是系統 Python。若系統 Python 沒有安裝 `transformers`、`torch` 等 GR00T dependencies，就會出現：

```text
ModuleNotFoundError: No module named 'transformers'
```

因此建議用：

```bash
python -m gr00t_policy_srv.groot_service_node
```

這樣會使用目前已 activate 的 Python 環境。

## 安裝 GR00T

如果尚未安裝 GR00T package，先執行：

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
cd ~/Isaac-GR00T
pip install -e .
```

`groot_runner.py` 也提供 import fallback。當目前 Python 環境找不到 `gr00t` 時，會依序嘗試：

1. ROS 參數 `gr00t_repo_path`
2. 環境變數 `GR00T_REPO_PATH`
3. 預設路徑 `~/Isaac-GR00T`

所以啟動 server 時建議明確指定：

```bash
-p gr00t_repo_path:=/home/robertlo/Isaac-GR00T
```

## Build

第一次建立 package，或有改 ROS2 package 內容時，需要 build。

```bash
conda deactivate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash

colcon build --symlink-install --packages-up-to gr00t_policy_srv

source install/setup.bash
```

如果有修改 `.srv` 介面，建議用乾淨一點的 build：

```bash
conda deactivate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash

colcon build --symlink-install --packages-up-to gr00t_policy_srv \
  --cmake-clean-cache

source install/setup.bash
```

## 何時需要重新 build

| 情況 | 是否需要 build |
| --- | --- |
| 修改 `groot_runner.py`、`groot_service_node.py`、`test_groot_client.py`、`groot_dataset_eval_client.py` | 建議 build，並重啟 server/client。 |
| 修改 `.srv` 介面 | 一定要 build，並重新 source `install/setup.bash`。 |
| 修改 `package.xml`、`setup.py`、`CMakeLists.txt` | 要 build。 |
| 只換 `model_path`、`instruction`、`device`、`embodiment_tag` | 不需要 build，只要重啟 server 或 client。 |
| 新開 terminal | 不需要 build，但一定要重新 source ROS2 和 workspace setup。 |

## Terminal A：啟動推論 Server

以下範例使用你原本 standalone inference 使用的權重：

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

python -m gr00t_policy_srv.groot_service_node --ros-args \
  -p gr00t_repo_path:=/home/robertlo/Isaac-GR00T \
  -p model_path:=nvidia/GR00T-N1.6-3B \
  -p embodiment_tag:=GR1 \
  -p device:=cuda \
  -p inference_mode:=pytorch
```

如果是為了和 standalone inference 圖做實驗比對，建議加上固定 seed：

```bash
  -p seed:=42
```

server 啟動成功後，會顯示目前模型的 video/state/action keys，例如 GR1 會看到類似：

```text
video_keys=['ego_view_bg_crop_pad_res256_freq20']
state_keys=['left_arm', 'right_arm', 'left_hand', 'right_hand', 'waist']
action_keys=['left_arm', 'right_arm', 'left_hand', 'right_hand', 'waist']
```

第一次使用 Hugging Face model id，例如 `nvidia/GR00T-N1.6-3B`，可能會下載權重，因此啟動會比較久。

### 一般使用與驗證實驗的啟動差異

平常給 robot、simulator 或其他 client 串接時，用上面的基本 server 指令即可，不一定要加 `seed` 或 `compile_model`。

如果是要和 `standalone_inference_script.py` 做圖形比對，建議使用較固定的實驗設定：

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

python -m gr00t_policy_srv.groot_service_node --ros-args \
  -p gr00t_repo_path:=/home/robertlo/Isaac-GR00T \
  -p model_path:=nvidia/GR00T-N1.6-3B \
  -p embodiment_tag:=GR1 \
  -p device:=cuda \
  -p inference_mode:=pytorch \
  -p seed:=42 \
  -p compile_model:=true
```

差異如下：

| 參數 | 一般使用是否必填 | 說明 |
| --- | --- | --- |
| `seed:=42` | 否 | 固定 random seed，方便和 standalone 圖做實驗比對。 |
| `compile_model:=true` | 否 | 啟用 `torch.compile`，更接近原本 standalone PyTorch inference；第一次推論會比較久。 |

## Terminal B：測試 Client

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

python -m gr00t_policy_srv.test_groot_client \
  --instruction "Pick up the object."
```

若要由 client 在單次 `/groot_infer` request 指定這次 response 只回傳前 N 步，可以加上 `--action-horizon`：

```bash
python -m gr00t_policy_srv.test_groot_client \
  --instruction "Pick up the object." \
  --action-horizon 4
```

mock client 會先呼叫 `/groot_get_spec`，再依照回傳 spec 建立一筆測試 request：

- image：隨機 RGB image
- state：預設 zero vector
- instruction：CLI 傳入的字串

如果成功，會看到：

```text
====== GR00T SPEC ======
success: True
message: ok
...

====== GR00T INFER RESULT ======
success: True
message: inference success
left_arm: shape=(16, 7)
...
```

這表示 ROS2 service 和 GR00T 推論流程已經成功跑通。

## Terminal B：使用 Dataset 驗證 ROS2 API

`test_groot_client.py` 只會送隨機 image 和 zero state，適合確認 server 是否能被呼叫，但不能驗證結果是否和原本 standalone inference 對齊。

若要驗證 ROS2 API 的資料打包、server observation 整理、action chunk 回傳是否正確，可以使用：

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

python -m gr00t_policy_srv.groot_dataset_eval_client \
  --gr00t-repo-path /home/robertlo/Isaac-GR00T \
  --dataset-path /home/robertlo/Isaac-GR00T/demo_data/gr1.PickNPlace \
  --embodiment-tag GR1 \
  --traj-ids 0 \
  --action-horizon 8
```

這支 client 會：

- 先呼叫 `/groot_get_spec`，取得目前 server 載入模型需要的 video/state/action keys。
- 把 `--action-horizon` 寫進每次 `/groot_infer` request，要求 server 只回傳該步數的 action chunk。
- 讀取 `demo_data/gr1.PickNPlace` 的真實 trajectory。
- 把 dataset 裡的 camera image、robot state、task prompt 打包成 `/groot_infer` request。
- 透過目前啟動中的 GR00T ROS2 server 做推論。
- 將 response 裡攤平的 action chunk 還原成 action array。
- 跟 dataset 裡的 GT action 計算 MSE/MAE。
- 輸出 GT vs prediction 圖。

預設圖片會存在：

```text
/home/robertlo/projects/inference_ws/src/ROS2-GR00T-Policy-Inference-Server/eval_outputs/
```

檔名會依 trajectory id 自動產生。

如果想改輸出位置，可以加：

```bash
--save-plot-dir /home/robertlo/projects/inference_ws/src/ROS2-GR00T-Policy-Inference-Server/eval_outputs
```

這個驗證流程對應原本 standalone 指令：

```bash
cd ~/Isaac-GR00T
source .venv/bin/activate

python scripts/deployment/standalone_inference_script.py \
  --model-path nvidia/GR00T-N1.6-3B \
  --dataset-path demo_data/gr1.PickNPlace \
  --embodiment-tag GR1 \
  --traj-ids 0 \
  --inference-mode pytorch \
  --action-horizon 8
```

如果兩邊使用相同 model、相同 dataset、相同 `embodiment_tag`、相同 `action_horizon`，且 seed 設定一致，兩張圖的趨勢應該要高度接近。這可以用來檢查 ROS2 API 是否把 observation 與 action chunk 處理正確。

建議判讀方式：

- 先確認兩張圖使用相同 trajectory、相同 action horizon。
- 觀察 GT action、pred action、紅色 inference point 的曲線趨勢是否一致。
- 不需要要求兩個 JPEG 檔案 binary/hash 完全相同，因為圖標題文字、JPEG 壓縮與渲染細節都可能造成像素差異。
- 若曲線走勢與 inference point 對齊，即可用來支持 ROS2 推論 API 的 observation 打包、server 推論、action chunk 還原流程是正確的。

## 指定測試 State

`test_groot_client.py` 可以用 `--state KEY=v1,v2,...` 覆蓋某個 state key。可重複指定多個 key：

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

python -m gr00t_policy_srv.test_groot_client \
  --instruction "Pick up the object." \
  --state left_arm=0,0,0,0,0,0,0 \
  --state right_arm=0,0,0,0,0,0,0 \
  --state left_hand=0,0,0,0,0,0 \
  --state right_hand=0,0,0,0,0,0 \
  --state waist=0,0,0
```

如果某個 state 的 horizon 大於 1，而你只提供單步 dimension，client 會自動 tile 到需要的 horizon。

## 查詢目前模型規格

也可以直接用 ROS2 service call 查 spec：

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 service call /groot_get_spec gr00t_policy_interfaces/srv/GrootGetSpec \
  "{include_details: true}"
```

目前 GR1 + `nvidia/GR00T-N1.6-3B` 實測會回傳類似：

```text
video_keys: ['ego_view_bg_crop_pad_res256_freq20']
video_horizon: 1
state_keys: ['left_arm', 'right_arm', 'left_hand', 'right_hand', 'waist']
state_horizon: 1
state_dims: [7, 7, 6, 6, 3]
language_keys: ['task']
language_horizon: 1
action_keys: ['left_arm', 'right_arm', 'left_hand', 'right_hand', 'waist']
action_horizon: 16
action_dims: [7, 7, 6, 6, 3]
```

## Service API

### `/groot_get_spec`

型別：

```text
gr00t_policy_interfaces/srv/GrootGetSpec
```

request：

| 欄位 | 型別 | 說明 |
| --- | --- | --- |
| `include_details` | `bool` | 保留欄位，目前設 `true` 即可。 |

response：

| 欄位 | 說明 |
| --- | --- |
| `success` / `message` | 是否成功與狀態訊息。 |
| `model_path` | 目前載入的 model path 或 Hugging Face model id。 |
| `embodiment_tag` | 目前使用的 embodiment tag。 |
| `video_keys` / `video_horizon` | video modality keys 與 temporal horizon。 |
| `state_keys` / `state_horizon` / `state_dims` | state keys、temporal horizon、每個 state key 的 dimension。 |
| `language_keys` / `language_horizon` | language keys 與 horizon。 |
| `action_keys` / `action_horizon` / `action_dims` | action keys、action chunk horizon、每個 action key 的 dimension。 |

### `/groot_infer`

型別：

```text
gr00t_policy_interfaces/srv/GrootInfer
```

request：

| 欄位 | 型別 | 說明 |
| --- | --- | --- |
| `instruction` | `string` | 給 GR00T 的語言任務描述。 |
| `video_keys` | `string[]` | 每張 image 對應的 video key。 |
| `video_images` | `sensor_msgs/Image[]` | RGB image。server 用 `rgb8` 讀取。 |
| `state_keys` | `string[]` | state keys。 |
| `state_values` | `float32[]` | 所有 state array 攤平後串接的數值。 |
| `state_dims` | `int32[]` | 每個 state key 在 `state_values` 中佔用多少個 float。 |
| `reset_episode` | `bool` | 若為 true，該次推論前會呼叫 `policy.reset({})`。 |
| `action_horizon` | `uint32` | 這次 request 希望 server 回傳的 action chunk 步數。`0` 表示使用 server 參數 `action_horizon`；若 server 參數也是 `0`，則回傳 policy 原始 horizon。 |

response：

| 欄位 | 型別 | 說明 |
| --- | --- | --- |
| `success` | `bool` | 推論是否成功。 |
| `message` | `string` | 狀態訊息或錯誤原因。 |
| `action_keys` | `string[]` | action key 清單。 |
| `action_modes` | `string[]` | 與 `action_keys` 對齊，描述每個 action chunk 要用 `ABSOLUTE` 或 `RELATIVE` 語義執行。現行 server 回傳的是 GR00T decode 後的 controller target，因此通常是 `ABSOLUTE`。 |
| `action_values` | `float32[]` | 所有 action key 的 action chunk 依序攤平後串接成的一串 float。 |
| `action_dims` | `int32[]` | 每個 action key 的 dimension。 |
| `action_horizon` | `uint32` | action chunk 的 temporal horizon。 |

## Request 資料格式

### Video

`video_keys` 和 `video_images` 依 index 成對：

```text
video_keys[i] 對應 video_images[i]
```

如果某個 video key 需要多個 temporal frames，可以重複 key：

```text
video_keys = ["camera", "camera", "camera"]
video_images = [frame0, frame1, frame2]
```

如果模型需要的 video horizon 大於 1，但 request 只送一張圖，runner 會自動複製同一張圖到需要的 horizon。

### State

`state_values` 是所有 state 攤平後串接起來的 array；`state_dims` 表示每個 key 佔用多少個值。

例如：

```text
state_keys = ["left_arm", "waist"]
state_values = [l0, l1, ..., l6, w0, w1, w2]
state_dims = [7, 3]
```

runner 會依模型的 `state_horizon` reshape 成：

```python
(1, state_horizon, D)
```

如果模型的 `state_horizon` 是 1，`state_dims` 通常就是該 state key 的 dimension。

### Action

`/groot_infer` response 的原始 action 是 flattened 格式，不是直接回傳 numpy array dict。以目前 GR1 權重為例：

```text
action_horizon = 16
```

service response 會包含：

```text
action_keys
action_modes
action_values
action_dims
action_horizon
```

`action_modes[i]` 對應 `action_keys[i]`，用來告訴 controller 該段 action values 是 `ABSOLUTE` target 還是 `RELATIVE` delta。現行 server 在 `policy.get_action()` 後回傳 decode 完的 target 值，因此預設是 `ABSOLUTE`。

client 端需要依這些欄位還原 action chunk：

```python
import numpy as np

values = np.asarray(result.action_values, dtype=np.float32)
actions = {}
offset = 0

for key, mode, dim in zip(result.action_keys, result.action_modes, result.action_dims):
    count = int(result.action_horizon) * int(dim)
    actions[key] = values[offset : offset + count].reshape(
        int(result.action_horizon),
        int(dim),
    )
    print(key, mode, actions[key].shape)
    offset += count
```

還原後，client 可以自行決定要執行前幾步，例如只取前 8 步：

```python
actions_to_execute = actions[key][:8]
```

也就是說，service 的輸出是 ROS2 傳輸用的 flattened float array；`ik_delta: (16, 6)`、`left_arm: (16, 7)` 這類形式是 client 還原後的語義格式。

### Franka 自訂資料的 Action 範例

如果 server 載入的是以 `demo_data/franka_stack_debug_5` 訓練出的 Franka checkpoint，並且使用 `NEW_EMBODIMENT`，action key 會依 Franka modality config 變成：

```text
action_keys = ["ik_delta", "gripper_cmd"]
```

真正的 ROS2 service response 會是：

```text
action_keys = ["ik_delta", "gripper_cmd"]
action_horizon = 16
action_dims = [6, 1]
action_values = 一串 float32 array
```

這串 response 的語義等價於以下 action chunk；client 端還原後會得到：

```text
ik_delta:    shape=(16, 6)
gripper_cmd: shape=(16, 1)
```

其中：

```text
ik_delta:
  模型一次預測未來 16 個 timestep。
  每個 timestep 有 6 個值：
  x, y, z, rx, ry, rz
  代表末端位姿 / IK 控制量的變化或命令。

gripper_cmd:
  模型一次預測未來 16 個 timestep。
  每個 timestep 有 1 個 gripper 值。
```

這裡的 `16` 是 Franka action config / checkpoint 決定的 policy 原始 action chunk 長度。預設情況下 server 會完整回傳這個原始長度；如果啟動 server 時設定 `action_horizon` 參數，server 會只回傳前 N 個 timestep，等同於把 client 端切前 N 步的動作移到 server 端。

```text
policy 輸出 16 步
server action_horizon:=8 時只回傳前 8 步
下一次再重新送 observation 給 server 推論
```

如果不設定 server 參數，也可以維持由 client 端自行裁切：

```python
ik_delta_to_execute = ik_delta[:8]
gripper_cmd_to_execute = gripper_cmd[:8]
```

在 ROS2 service response 裡，這些 action 會先被攤平成 `action_values` 傳輸；client 端可依 `action_keys`、`action_dims`、`action_horizon` 還原回：

```text
ik_delta:    (16, 6)
gripper_cmd: (16, 1)
```

換句話說，service 本身不會直接回傳：

```python
{
    "ik_delta": np.ndarray(shape=(16, 6)),
    "gripper_cmd": np.ndarray(shape=(16, 1)),
}
```

這個 dict / array 形式是 client 端依 flattened response 還原後得到的使用形式。

`gripper_cmd` 的實際控制語意要依資料集定義與 robot controller 決定。若控制端需要二值開合，可以在 client 端依需求做 threshold，例如大於 0 視為 open，小於等於 0 視為 close。

## Server 參數

| ROS 參數 | 預設值 | 說明 |
| --- | --- | --- |
| `model_path` | 空字串 | 必填。可為本機 model/checkpoint 目錄，或 Hugging Face model id，例如 `nvidia/GR00T-N1.6-3B`。 |
| `embodiment_tag` | `NEW_EMBODIMENT` | 可填 enum name，例如 `GR1`，或 enum value，例如 `gr1`。 |
| `device` | `cuda` | 可填 `cuda`、`cuda:0` 或 `cpu`。 |
| `inference_mode` | `pytorch` | 可填 `pytorch` 或 `tensorrt`。 |
| `trt_engine_path` | 空字串 | TensorRT mode 時必填。 |
| `compile_model` | `false` | PyTorch mode 下啟用 `torch.compile`；第一次推論會比較慢。 |
| `strict` | `true` | 是否使用 GR00T policy validation。 |
| `seed` | `-1` | 設為非負整數時會設定 random seed，並開啟較 deterministic 的 PyTorch 設定，方便實驗比對。 |
| `gr00t_repo_path` | 空字串 | 當 Python 找不到 `gr00t` package 時，用來指定 Isaac-GR00T repo 路徑。 |
| `action_horizon` | `0` | server 預設回傳的 action chunk horizon。`0` 表示不裁切，維持 policy 原始輸出；正整數表示預設只回傳前 N 步，且 N 不能大於 policy 原始 action horizon。client request 若指定 `action_horizon > 0`，會覆蓋這個 server 預設值。 |

`/groot_infer` 每次 request 和 server 參數的優先順序如下：

```text
request.action_horizon > 0
  使用 request 指定的步數
否則如果 server -p action_horizon > 0
  使用 server 啟動時指定的預設步數
否則
  回傳 policy / checkpoint 原始 action horizon
```

### 不調整 action horizon 的啟動方式

不帶 `action_horizon` 參數時，server 會維持原本行為，完整回傳 checkpoint / modality config 決定的 action chunk 長度，例如 Franka checkpoint 常見是 16 步：

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
python -m gr00t_policy_srv.groot_service_node --ros-args \
  -p gr00t_repo_path:=/home/robertlo/Isaac-GR00T \
  -p model_path:=/home/robertlo/Isaac-GR00T/outputs/groot_franka_stack_plusto2k_no_diffusion/checkpoint-5000 \
  -p embodiment_tag:=NEW_EMBODIMENT \
  -p device:=cuda:0 \
  -p inference_mode:=pytorch \
  -p seed:=42
```

也可以明確指定 `-p action_horizon:=0`，效果相同：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
python -m gr00t_policy_srv.groot_service_node --ros-args \
  -p gr00t_repo_path:=/home/robertlo/Isaac-GR00T \
  -p model_path:=/home/robertlo/Isaac-GR00T/outputs/groot_franka_stack_plusto2k_no_diffusion/checkpoint-5000 \
  -p embodiment_tag:=NEW_EMBODIMENT \
  -p device:=cuda:0 \
  -p inference_mode:=pytorch \
  -p seed:=42 \
  -p action_horizon:=0
```

### 設定 server 預設只回傳前 N 步的啟動方式

例如想讓 server 在 client request 沒有指定 `action_horizon` 時，預設每次 response 回傳前 4 步：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0 \
python -m gr00t_policy_srv.groot_service_node --ros-args \
  -p gr00t_repo_path:=/home/robertlo/Isaac-GR00T \
  -p model_path:=/home/robertlo/Isaac-GR00T/outputs/groot_franka_stack_plusto2k_no_diffusion/checkpoint-5000 \
  -p embodiment_tag:=NEW_EMBODIMENT \
  -p device:=cuda:0 \
  -p inference_mode:=pytorch \
  -p seed:=42 \
  -p action_horizon:=4
```

此時 `/groot_get_spec` 的 `action_horizon` 會回報 4，`/groot_infer` 的 response 也只會包含每個 action key 的前 4 個 timestep。

### 由 client request 指定單次 action horizon

server 可以不設定 `-p action_horizon`，由 client 在每次 request 內指定：

```bash
python -m gr00t_policy_srv.test_groot_client \
  --instruction "Pick up the object." \
  --action-horizon 4
```

dataset eval client 的 `--action-horizon` 也會寫進 `/groot_infer` request：

```bash
python -m gr00t_policy_srv.groot_dataset_eval_client \
  --gr00t-repo-path /home/robertlo/Isaac-GR00T \
  --dataset-path /home/robertlo/Isaac-GR00T/demo_data/gr1.PickNPlace \
  --embodiment-tag GR1 \
  --traj-ids 0 \
  --action-horizon 4
```

修改 `GrootInfer.srv` 後，server 和 client 都必須重新 build 並重新 source workspace：

```bash
conda deactivate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to gr00t_policy_srv --cmake-clean-cache
source install/setup.bash
```

## TensorRT 模式

`groot_runner.py` 有保留 TensorRT DiT wrapper，可用 `inference_mode:=tensorrt` 啟動：

```bash
conda deactivate
source ~/Isaac-GR00T/.venv/bin/activate
cd /home/robertlo/projects/inference_ws
source /opt/ros/humble/setup.bash
source install/setup.bash

python -m gr00t_policy_srv.groot_service_node --ros-args \
  -p gr00t_repo_path:=/home/robertlo/Isaac-GR00T \
  -p model_path:=/path/to/gr00t/model \
  -p embodiment_tag:=GR1 \
  -p device:=cuda:0 \
  -p inference_mode:=tensorrt \
  -p trt_engine_path:=/path/to/dit_model_bf16.trt
```

TensorRT 模式需要目前 Python 環境有 `tensorrt`，且 CUDA 可用。

## Troubleshooting

### `ModuleNotFoundError: No module named 'gr00t'`

代表目前 Python 找不到 Isaac-GR00T。請確認有指定：

```bash
-p gr00t_repo_path:=/home/robertlo/Isaac-GR00T
```

或設定：

```bash
export GR00T_REPO_PATH=/home/robertlo/Isaac-GR00T
```

### `ModuleNotFoundError: No module named 'transformers'`

代表目前 Python 不是 GR00T 的 ML 環境。請不要用 `ros2 run`，改用：

```bash
source ~/Isaac-GR00T/.venv/bin/activate
python -m gr00t_policy_srv.groot_service_node --ros-args ...
```

### `Missing required GR00T key`

代表 request 沒有送模型需要的 video/state key。先查：

```bash
ros2 service call /groot_get_spec gr00t_policy_interfaces/srv/GrootGetSpec \
  "{include_details: true}"
```

再依回傳的 `video_keys`、`state_keys` 準備 request。

### 推論成功但動作看起來沒有意義

`test_groot_client.py` 是 smoke test，送的是隨機 image 和 zero state，不代表真實任務行為。要得到有意義的 action，需要由真實 robot 或 simulator 送入正確 camera frame、robot state 和 language instruction。

### `test_groot_client.py` 沒有輸出 GT vs prediction 圖

這是正常的。`test_groot_client.py` 是 smoke test，不讀 dataset，也沒有 ground truth action。若要 GT vs prediction 圖，請使用：

```bash
python -m gr00t_policy_srv.groot_dataset_eval_client \
  --dataset-path /home/robertlo/Isaac-GR00T/demo_data/gr1.PickNPlace \
  --embodiment-tag GR1 \
  --traj-ids 0 \
  --action-horizon 8
```

### 為什麼 service response 不是 `ik_delta: (16, 6)`？

這是正常的。ROS2 `.srv` 不適合直接傳 Python dict 或 numpy array，因此 `/groot_infer` 會回傳 flattened 傳輸格式：

```text
action_keys
action_modes
action_values
action_dims
action_horizon
```

`test_groot_client.py`、`groot_dataset_eval_client.py` 和未來的 robot / simulator client 需要把這些欄位還原成具名 action chunk，例如：

```text
ik_delta:    (16, 6)
gripper_cmd: (16, 1)
```

## 與 standalone inference 的差異

原本 standalone 用法：

```bash
python scripts/deployment/standalone_inference_script.py \
  --model-path nvidia/GR00T-N1.6-3B \
  --dataset-path demo_data/gr1.PickNPlace \
  --embodiment-tag GR1 \
  --traj-ids 0 \
  --inference-mode pytorch \
  --action-horizon 8
```

standalone 會：

- 讀 dataset。
- 取指定 trajectory。
- 用 dataset observation 推論。
- 拿 GT action 做 MSE/MAE。
- 輸出 GT vs prediction 圖。

ROS2 server 會：

- 啟動時載入模型。
- 等外部 client 送 observation。
- 回傳 action chunk。
- 不讀 dataset。
- 不產生 GT 比較圖。

`groot_dataset_eval_client.py` 則是專門為了驗證 ROS2 API 新增的測試 client。它會讀 dataset，但模型推論仍然透過 ROS2 server 完成：

```text
dataset image/state/instruction
→ /groot_infer request
→ groot_service_node
→ policy.get_action()
→ action chunk response
→ GT vs prediction plot
```

因此它可以用來比對「原本 standalone 直接呼叫 policy」和「現在透過 ROS2 service 呼叫 policy」的結果是否一致。

## 目前已驗證狀態

目前已完成兩層驗證。

第一層是 smoke test：確認 ROS2 service 能正常啟動、收到 request，並回傳 action chunk。

```bash
python -m gr00t_policy_srv.groot_service_node --ros-args \
  -p gr00t_repo_path:=/home/robertlo/Isaac-GR00T \
  -p model_path:=nvidia/GR00T-N1.6-3B \
  -p embodiment_tag:=GR1 \
  -p device:=cuda \
  -p inference_mode:=pytorch
```

搭配：

```bash
python -m gr00t_policy_srv.test_groot_client \
  --instruction "Pick up the object."
```

成功時會回傳：

```text
success: True
message: inference success
```

並印出 `left_arm`、`right_arm`、`left_hand`、`right_hand`、`waist` 的 action chunk。

第二層是 dataset evaluation：使用真實 `demo_data/gr1.PickNPlace` observation 走 ROS2 API，輸出 GT vs prediction 圖，再和原本 standalone inference 產生的圖做比較。

比對作法：

- 使用相同 model、相同 dataset、相同 `embodiment_tag`、相同 `traj_id`、相同 `action_horizon`。
- 先跑 `groot_dataset_eval_client.py` 取得 ROS2 API 的 GT vs prediction 圖。
- 再跑 `standalone_inference_script.py` 取得原本流程的 GT vs prediction 圖。
- 比對兩張圖的 GT action、pred action、紅色 inference point 是否對齊。
- 圖檔不需要 hash 完全相同；只要曲線走勢與 inference point 一致，就可以用來驗證 ROS2 推論 API 的 observation 打包、server 推論、action chunk 還原流程。
