# 云顶之巢 R1 · AutoDL 部署包

这是供 AutoDL CPU 实例（按量计费，32 核）使用的**只读诊断部署包**。仓库公开，免登录可直接 `git clone`。

- 源码：`engine/`（规则引擎）、`ml/`、`scripts/`、`tests/`、`third_party/`、`experiments/`
- 模型：`weights/model-only/` 14 个 `.pt`，只保留模型状态张量（去掉 Adam 优化器/无关负载），逐张量与原冻结检查点一致
- 冻结协议：`experiments/r1-generator-diagnostics-v1.json`，其中 `weights.*.sha256` 是精简后文件的哈希
- 入口：`bootstrap.sh --run`

## 创建实例后的一键初始化

在 AutoDL「租用新实例」直接创建实例（推荐基础镜像 PyTorch 2.1.2 / Python 3.10 / CUDA 11.8；CPU 任务不用 GPU），等它 running 后打开 JupyterLab，在 Terminal 里执行：

```bash
source /etc/network_turbo >/dev/null 2>&1
rm -rf /root/autodl-tmp/yunchao-r1-kit
git clone --depth 1 https://github.com/PYUDNG/yunchao-r1-kit.git /root/autodl-tmp/yunchao-r1-kit
bash /root/autodl-tmp/yunchao-r1-kit/bootstrap.sh --run
```

`bootstrap.sh --run` 会：检查 torch/numpy → 核对 14 个权重 SHA-256 → 编译 C++ 规则引擎 → 执行只读诊断。诊断输出默认在 `/root/autodl-tmp/yunchao-diag-output/coevo-critic`。

只准备环境不立刻跑：

```bash
bash /root/autodl-tmp/yunchao-r1-kit/bootstrap.sh
```

换诊断目录/worker 数：

```bash
YUNCHAO_DIAG_OUT=/root/autodl-tmp/my-diag YUNCHAO_WORKERS=32 bash bootstrap.sh --run
```

## 诊断规模（冻结）

10 个冻结模型（2 个强父代 + 4 个训练块的 GAE/MC 最终子代），每个 24 轮 × 48 局 = 1,152 局，共 **11,520 局**；40% 自博弈 / 60% 混合冻结对手、temperature 1、2~8 人与九事件、沿用各块原三对手；只读，不更新任何参数、不写权重。预计 AutoDL 32 核 CPU 数分钟到十余分钟。

## 注意

- 本仓库只含诊断所需文件，不是本地完整项目的研究档案；`docs/r1-*.md`、`checkpoints/` 大档案不在这里。
- AutoDL 普通容器实例的创建接口**没有**“从 GitHub 仓库”或 `start_command` 字段；因此 GitHub 拉取是在实例启动后的 JupyterLab 终端里用上面的命令完成。`tools/autodl-cpu-sniper` 的 v2 抢机脚本会在抢到后给出「复制实例初始化命令」按钮，复制内容就是上面的拉取 + 运行命令。
- 通过 `git clone` 得到的 `.git` 会让诊断摘要记录本仓库 commit；不需要额外配置。

## 本仓库内的抢机脚本

`tools/autodl-cpu-sniper/autodl-cpu-sniper.user.js` 是 v2.0.0 算力市场直创脚本的副本（与本地项目同步）。把它安装进 Violentmonkey 后，在 https://www.autodl.com/create 运行；抢到后按钮会复制本仓库的初始化命令。



## 动作打分结构试点（2026-12-20）

- 新冻结协议：`experiments/r1-action-scoring-pilot-v1.json`；8 runs（两臂×四块）各96×48局。
- `weights/full/` 的两个强父代带 Adam（继承父优化器必需）；其余评估/对手权重在 `weights/model-only/`。
- 训练由 `scripts/r1_action_scoring_driver.py --repo <repo> --exp <证据目录> --concurrency 2` 驱动；评估见 `scripts/r1_action_scoring_make_eval.py` 和 `scripts/r1_coevo_stress.py`。
- 这些是研究试验说明；默认模型/规则/UI 不变。
