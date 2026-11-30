# V038 SuperMimic migration and two GMR clips

日期：2026-11-30。状态：迁移、两个 GMR 样本验证、4090 试训及独立评估已完成；pilot 行为未通过，不晋级。
用户指定分支：`robot/pikachu_v038`；只处理两段小样本，不生成全量数据集。

## 身份与来源

- SuperMimic `base_commit`: `5fb92297ab4fe3d86629d9f0c635334791bb0d5f`。
- mjlab 规范与 V038 资产来源 `base_commit`: `52fb34a5a5e88ad73b104ef3ce3be0d1b5c59a94`。
- 仿真依赖 mjlab_research：`379c55e88b1dec73f93943e524a879b2ebbf45c5`；不混入旧 mjlab Python 包。
- `spec_read`（相对工作区 mjlab）：`spec/agent-defaults.md`、`spec/git-management.md`、`spec/model-import.md`、`spec/training-task.md`、`spec/training-environment.md`、`spec/experiment-logging.md`、`spec/evaluation-report.md`、`spec/video-recording.md`、`spec/templates/experiment-readme.md`、`spec/templates/run-readme.md`。
- V038 XML/URDF/mesh 逐文件哈希：`src/supermimic/assets/pikachu_v038/source_manifest.json`。
- GMR 提交、校准脚本哈希、BVH/输出哈希：本目录 `gmr_source_manifest.json`。
- GMR 有用户原有未提交修改；未修改或提交该仓库，仅运行其 helper，并登记实际来源哈希。

## 接入内容

Task ID：`Mjlab-Tracking-Flat-Pikachu-V038-SuperMimic-GenCoord`。
身体来自独立 V038 资产；23 关节按名称保序。尾关节范围扩展至 [-130°,15°] 以兼容过渡，原 XML 保持不变。
默认站姿沿用 V038 constants。位置目标为 `q_default + 0.5 * raw_action`；原生 action 无额外 raw clip，电机限力由 V038 actuator 配置负责。
actor 输入为重力、IMU 角速度、带 encoder bias 的相对关节角、关节速度与上一动作，共 75 维；未来目标单独输入，history=1。
GenCoord full state=59，representation=56，prediction=29，goal=550，sim context=27。
奖励沿用 SuperMimic tracking 各项及 action-rate/joint-limit 惩罚；终止沿用 root 位置/姿态规则。
train/play 的随机化差异保留在 factory；play 固定摩擦、COM 和 encoder bias，关闭 reset 姿态/速度/关节扰动。

补齐了本地有效配置、run manifest、TensorBoard、带迭代编号的原子 checkpoint 和精确 final save。
checkpoint 包含 actor/critic/world model、normalizer、optimizer、RNG 和采样统计。
恢复语义是恢复学习器后重建仿真和经验池，再采集；不宣称逐 bit 或原仿真状态续接。
训练中不导出 ONNX；支持离线 checkpoint 回放。

## 自动重映射

复用 GMR `ik_config_manager` 中的对称 scale 优化、位置偏移与四元数偏移 helper；绕过无限循环 viewer。
用 V038 直腿零位和 GMR 的 TPOSE.bvh 自动标定，根高度缩放由实际 V038 贴地高度/人体根高计算，因为相对位置优化不能识别绝对根高。
手臂匹配 V038 的肩与肘，而不是直接复用旧机器人的对应表。头尾没有人体匹配目标，保持 IK 初始化的零位。
仅用 `walk1_subject1` 和 `dance1_subject1` 各前 180 源帧；插值至 50Hz，每段 299 帧、5.98 秒。
使用逐帧 mesh 最低点贴地，保留该处理和修正范围；这只是运动学参考，不证明动力学可执行或接触无滑移。

```bash
uv run --no-project --python /path/to/existing/gmr/bin/python python scripts/build/build_v038_gmr_motions.py \
  --gmr-root /path/to/GMR --output data/pikachu_v038 --frames 180 \
  --clips walk1_subject1 dance1_subject1
```

生成的 NPZ 不入 Git；校准 JSON 和数据清单随本记录保存。没有复用旧 transition NPZ。

## 验证与产物

- 资产可编译，nq=30/nv=29，23 hinge，24 tracked bodies；源哈希、名称、正质量/惯量、尾限位有测试。
- FK 与 MuJoCo 非对称姿态位置对照、FK 梯度、非零 encoder bias、checkpoint 参数/optimizer 恢复与错误契约拒绝均有回归测试。
- `uv run --no-sync ruff check src scripts ...`、`ruff format` 和 `pytest tests/` 已执行；210 项测试通过。
- 4 环境 zero/random 各 15 步；walk 初次 sensor 最大绝对误差 9.54e-7，reward 2.98e-8；数据在 `logs/retarget/metrics/`。
- 两段参考视频：`logs/retarget/evaluation/video/fixed__{walk1_subject1,dance1_subject1}.mp4`；1280×720/H.264/yuv420p/50Hz，5.98s，另有逐帧时间与哈希 manifest。视频是直接设置 qpos 的运动学回放，不是策略表现。

```bash
MUJOCO_GL=egl uv run python scripts/eval/check_v038_pipeline.py \
  --motion data/pikachu_v038/walk1_subject1.npz --output logs/retarget/metrics/walk_pipeline.json
MUJOCO_GL=egl uv run python src/supermimic/scripts/record_reference.py \
  --motion data/pikachu_v038/walk1_subject1.npz \
  --output logs/retarget/evaluation/video/fixed__walk1_subject1.mp4
```

对 dance 使用对应文件名执行同样检查。首中末帧检查和 ffprobe 编码校验用于视频 QA。
dance 的观测最大误差 5.51e-7，奖励最大误差 2.98e-8。
原始轨迹的限位、最大关节速度与贴地修正数值见数据清单；速度上限不等于实际电机可持续能力。

## 试训计划与停止条件

实验：`logs/rsl_rl/pikachu_v038/tracking-flat/gmr-two-clips-e01/`。
先短 smoke 检查学习、精确 final save、恢复与回放；再运行 256 env × 3000 个采集循环 pilot，seed=42。
Pilot 门槛：loss/状态有限、正常保存且可恢复、两段参考分别可回放和评估；学习方向还需要与初始策略固定协议比较。
遇到非有限数值、OOM 或保存失败即停止并保留错误。未通过独立行为评估不进入 full、不晋级模型。
训练入口的 iteration 是采集循环，不等于梯度更新次数；总目标 3000 对应 final `model_2999.pt`。

```bash
bash scripts/train/run_v038.sh 3-pilot E01-R04-26-11-30 3000 256
uv run python src/supermimic/scripts/play.py Mjlab-Tracking-Flat-Pikachu-V038-SuperMimic-GenCoord \
  --checkpoint-file logs/rsl_rl/pikachu_v038/tracking-flat/gmr-two-clips-e01/3-pilot/E01-R03-26-11-30/checkpoints/model_2999.pt \
  --motion-file data/pikachu_v038/walk1_subject1.npz --viewer viser
```

## 范围与例外

用户明确指定迁入 SuperMimic 独立仓库与 `robot/pikachu_v038` 分支，因此源码保存在本仓库 `src/supermimic`，不向旧 mjlab 写入另一套任务，也不按其 task/exp 前缀改写用户分支名。
原规范只针对 mjlab；本次尽量沿用其产物/来源/训练门禁。原生 runner 无 `--agent.export-onnx` 参数，因此通过实际移除训练期导出路径实现同样约束。
参考视频使用原生 MuJoCo renderer 直接回放 qpos，以验证数据；不冒充 ManagerBasedRlEnv 的闭环评估。
新研究 viewer 尚未完成旧 mjlab 专属 Controlled push/弹丸接口适配，不宣称通过该门禁或可部署。
本轮不做 full、模型晋级或实机控制；按用户要求仅验证两个样本。

源 URDF 保留上游空行中的尾随空格，以维持源字节和 SHA-256；`git diff --check` 的对应告警为来源保真例外。新增 Python/文档没有该问题。

## 实际结果

训练代码 `2ffe7f370b4e845293c8c83c7a4bb0a047a762ef`。实际 pilot 为 `3-pilot/E01-R03-26-11-30`，256 env × 3000 采集循环，seed=42；退出码 0，耗时约 89.5 秒（本轮初始化计入，首次 smoke 编译另计）。
末尾 checkpoint SHA-256：`78dfdfb147bc53afd81974dbafac8fac2404406dd17d0e08a7899379b6e73464`，传输前后校验一致。

| 动作 | 初始策略失败前时长 | Pilot 失败前时长 | Pilot 平均身体误差 |
| --- | --- | --- | --- |
| 走路 | 0.88 s | 5.00 s | 14.66 cm |
| 跳舞 | 1.12 s | 5.06 s | 14.44 cm |

预先声明门槛是至少覆盖 80% 片段且平均身体误差 <5 cm。两段均未通过误差门槛，且均提前终止/翻倒；没有启动 full，没有模型晋级。更长的失败前时长不代表准确跟踪；各均值覆盖不同存活区间，不能直接当作同时间窗口的误差比较。

[完整评估摘要](pilot_evaluation_summary.json)。本地与 4090 的原始 CSV、TensorBoard、视频和 run manifest 均保存在相同相对 run 目录。
基线来自同一个 pilot 的 `model_0.pt`，而非 64-env smoke 的随机初始化。仅一个评估 seed，未做扰动或部署验收。
评估协议代码和阈值在评估前已固定；独立协议 JSON 在评估后据固定代码/命令补写，已显式标注来源，不当作正式验收证据。没有生成训练曲线图片，原始 TensorBoard event 已保留。

Smoke R02 正常保存 `model_23.pt`；R03 实际恢复学习器/优化器/normalizer/采样统计，从 iteration 24 跑至 79，正常保存 `model_79.pt`，SHA-256 `86438b36270fbd8a60f97ced6cc53ee6dee7b6e3a443535a6e417c284d095606`。
Smoke R01 是参数解析失败，pilot R01/R02 是 GitHub HTTPS 校验连接失败，均未开始相应仿真；原始日志保留。4090 origin 改用同一 GitHub 仓库的既有认证 SSH，随后 SHA 核对通过。

下一步建议：先检查 V038 尺度对应的奖励宽度、终止阈值和世界模型长时误差，再做下一轮小样本实验；本轮未执行这些额外调参。
