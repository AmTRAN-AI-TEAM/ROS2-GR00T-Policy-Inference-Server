# ROS2 GR00T Inference Server Agent Instructions

- 先閱讀 `README.md`、`.srv` 介面與 `groot_runner.py` 的 observation mapping。
- GR00T source 位於 `/home/robertlo/projects/Isaac-GR00T`；checkpoint 位於外接 artifact root。
- 修改 service、runner 或 interface 後重新 build，並執行 mock client 或 dataset API smoke test。
- 不提交 checkpoint、`eval_outputs/`、GPU cache 或 secrets。
- 不把 GPU inference 或真機控制宣稱為已驗證，除非實際執行並記錄環境。
