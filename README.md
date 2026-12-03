# test-deployment-model

用 vLLM 部署 Qwen2.5-7B-Instruct，对比**算子融合（operator fusion）前后**的
精度与性能指标变化。

- 参考实现（fusion off）：`--enforce-eager` + `custom_ops=["none"]`，
  RMSNorm / residual-add / SiLU-Mul 各自是一颗独立 kernel，无 torch.compile，无 CUDA Graph。
- 融合实现（fusion on）：`-O2`，vLLM 融合 kernel（`fused_add_rms_norm`、
  `silu_and_mul`）+ Inductor 图融合 + FULL_AND_PIECEWISE CUDA Graph，
  并显式打开 `fuse_norm_quant` / `fuse_act_quant` / `enable_qk_norm_rope_fusion`。
- 中间臂 `inductor`（只开 torch.compile，关融合 kernel）用来把
  “Inductor 图融合” 与 “vLLM 融合 kernel” 的贡献分开，避免把两者的收益
  混成一个数字。

## 为什么这算“算子融合前后”

vLLM 的融合是编译期做的事，分两层，这一对实验把它们整体打开/整体关闭：

1. **融合 kernel（custom ops）**。`RMSNorm+residual` 合成一次读写
   (`vllm::fused_add_rms_norm`)，`SiLU+Mul` 合成 `vllm::silu_and_mul`。
   关掉后是 3 次独立 kernel + 2 次 HBM 往返。
2. **Inductor 图融合 + 自定义 pass**。`-O2`/`VLLM_COMPILE` 下 vLLM 在
   Dynamo/Inductor 上跑自己的 pass 管线（`PassConfig`：`fuse_norm_quant`、
   `fuse_act_quant`、`enable_qk_norm_rope_fusion` …），并把 attn 之外的部分
   用 CUDA Graph 捕获。

`PassConfig` 的 FP8 类融合（`fuse_norm_quant`/`fuse_act_quant`）只在
FP8 量化权重 + SM89+ 上真正生效；本任务用 BF16 权重 + A10(SM86)，
这两个 flag 会被显式打开并**如实记录为未生效**（`metrics/fusion_flags.json`
里同时记录 “requested” 与 “actually applied”），不谎报收益。实际生效的是
融合 kernel + Inductor 融合 + CUDA Graph 这三项，定量结果见 `report/`。

## 目录

    src/common/config.py        单一事实来源（镜像 tag / OSS 布局 / 实验矩阵 / 规格）
    src/common/io_utils.py      结构化日志、原子写、checklist 落盘
    src/serve/                  vllm serve 启动器（把实验矩阵翻译成 CLI 参数）
    src/eval/                   lm-eval harness（local-completions 打已经部署的服务）
    src/bench/                  vllm bench serve（吞吐 + 延迟）
    src/report/                 汇总指标、出 markdown 对比表
    src/docker/Dockerfile       唯一镜像，构建于 ACR 云端
    src/k8s/gen/                由 scripts/gen_manifests.py 生成，勿手改
    scripts/                    工作流编排（stage0 检查 / stage2 构建 / stage3 运行 / 清理）
    checklists/                 每一步校验清单（stage0..stage3）
    logs/                       执行日志

## 关键约束

- 本地只写代码与调云 API：本地不拉镜像、不下载模型/数据集、不跑推理。
- 集群与 ACR 同在 cn-shanghai，OSS 桶也在 cn-shanghai → 一律走内网
  （`oss-cn-shanghai-internal` / `*-vpc` 镜像域名）。
- GPU 节点用完立即缩到 0 并删除集群，避免空转计费。