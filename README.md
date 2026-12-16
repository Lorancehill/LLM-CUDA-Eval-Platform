# LLM-CUDA-Eval-Platform

[实验协议 v2.1 冻结版](protocols/v2.1/protocol.md) · `protocol-v2.1-frozen`。在项目根目录执行 `python verify_protocol.py` 可离线核验文件、区组顺序、统计功效与历史数据，无需 API 或 GPU。

让大模型自动生成、评测并迭代优化 CUDA 矩阵乘法内核的闭环平台。目标：验证「LLM + 硬件画像（Nsight Compute）+ RAG 知识库」能否稳定产出超越 naive 实现、甚至接近手写优化的算子代码。

当前阶段：单机 RTX 5060（sm_120）上跑通生成 → 编译 → 运行 → 校验 → 画像 → 反馈 → 再生成的自动迭代闭环，配套批跑 / 预检 / 看板 / 微基准 / 知识库（自蒸馏）。

## 核心闭环

1. **生成**：`async_eval.py` 调 DeepSeek API，要求模型输出 matmul 内核和 launch_gemm 启动函数。
2. **沙箱评测**：`docker run`（`nvidia/cuda:12.8.2-devel-ubuntu22.04`）内 `nvcc -arch=sm_120` 编译并跑 `TIMING_REPEATS` 次取中位数。
3. **校验**：`validate.py` 与 float64 参考矩阵做按尺寸校准的容差比对。
4. **画像**：优先宿主 `ncu`（kernel-only 可信计时 + 硬件指标），失败降级 `roofline.py` 的 counter-free 指纹。
5. **反馈**：`eval_logic.py` 结构化编译错误（行号 + 出错行源码）/ 瓶颈反馈喂回模型继续迭代。
6. **知识库**：`rag.py` 策略卡检索注入 + 自蒸馏候选卡 + 置信度更新（人工 review 后合并）。

## GEMM v3 与官方对照

方阵仍写 N。矩形写 MxNxK，表示 A[M,K] 乘 B[K,N]，FP32 行主序。支持非整除边界，实际规模受显存、主存、超时和 32 位索引限制。每个候选由平台补充 main，读取五组输入，逐组全矩阵对照 CPU FP64，全部通过方可进入排名。第 1 组沿用原公式，第 2、3 组是非负随机输入，第 4 组是带符号的 1/8 整数倍，第 5 组测试抵消和零值。前 3 组沿用误差容限，第 4 组在 K ≤ 262144 时精确比较，第 5 组精确比较。validation_errors 按顺序记录超差元素数。新旧协议不能直接合并统计；原始实验保留不动。

~~~bash
# 仅检查调度
python run_experiment.py --exp rectangular01 --sizes 512,257x509x127,1x7x3 --kb 0,1 --order-seed 42 --dry-run
# 生成评测需要 API，默认宿主画像有执行生成代码的风险，建议禁用
HOST_NCU=0 SIZES=257x509x127 python async_eval.py

# 独立官方基准，无模型调用。方阵必须在此脚本中写三维。
bash baselines/gemm.sh > timings.csv
python baselines/summarize_gemm.py timings.csv > summary.csv
# 可选 CUTLASS，传入含 include/ 的目录
CUTLASS_ROOT=/path/to/cutlass bash baselines/gemm.sh 512x512x512 > comparison.csv
# 可选 NCU，传入含 ncu 的目录，只分析预选的 512 内核
NCU_ROOT=$HOME/.local/nsight-compute/2026.4.0 bash baselines/gemm.sh 512x512x512 > profile.csv
~~~

基准使用 CUDA 12.8.2 容器、sm_120、cuBLAS pedantic SGEMM、FP64 DGEMM 参考、GPU Event。通用内核网格 y 上限对应 M ≤ 524280。tile8/16/32 前 7 轮选参数，后 14 轮报告中位数。exp1b 的两个历史内核只在 256/512/1024/2048 方阵启用，变更为模板参数和匹配网格。多次调用共享输入缓冲区。通用基准与模型生成路径独立，避免将基准函数作为生成代码执行。

### 正确性对照实验

用 `python study_correctness.py > validation.csv` 在本地 GPU 执行受控缺陷实验，无需模型。每行是一种形状、种子与实现的组合；五个输入列为超差元素数。reject_v1/v2/v3 表示分别使用第一组、前三组和全部五组时是否拒绝。单行输入的 transpose_A 是等价实现，统计缺陷时应排除。有限输入测试不能证明任意输入正确或排除访存错误。

### L3 运行时检查

生成评测的默认驱动为每个 A、B、C 缓冲区两端各留 256 字节，逐输入检查标记及 A/B 原值，检查开销在 CUDA Event 区间外。guard_only 只代表轻量检查，不能确认没有越界读、竞争或同步错误。不会改变独立的 baselines/gemm.sh。

- 先执行 `python study_l3.py > study.json`，仅用本地固定候选和 NVIDIA Docker，关闭宿主 NCU。四种工具先跑无缺陷对照，对照通过才测对应故障探针。查看 JSON 中的 status，不要仅看进程退出码。
- 确认环境支持后用 `L3_SANITIZER=1 HOST_NCU=0 SIZES=17x13x7 python async_eval.py` 启用严格模式（需要 API）。数值校验后按原始分配大小重新编译，顺序运行 memcheck、racecheck、initcheck、synccheck，任何一项未通过即停止本轮。每项超时由 L3_TIMEOUT_SECONDS 控制，默认 120 秒；批跑注意总时限。
- 每轮 JSON 记录 l3.guard/status/tools。严格模式仅 pass 进入排名。finding 为明确诊断；unavailable、inconclusive、timeout 不作内核缺陷归因。批跑汇总增加 l3_best、l3_last 后缀列，工具未完成的运行标为 unverified。旧数据 unknown。
- 参考 [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)。WSL 上若出现 WDDM debugger interface 初始化失败，请先由管理员核对 Windows 端调试接口配置。

## 快速开始

```bash
# 环境
pip install -r requirements.txt
cp .env.example .env   # 或直接写 .env：DEEPSEEK_API_KEY=sk-xxx

# 预检（密钥 / GPU / ncu / Docker / 磁盘 / 单测）
python preflight.py

# 单次评测（默认 256,512,1024 三尺寸）
python async_eval.py

# 正式实验（kb on/off × 3 重复，带实验标签，推荐先 dry-run 验证链路）
python run_experiment.py --exp pilot01 --order-seed 42 --sizes 256,512,1024 --kb 0,1 --repeats 3 --dry-run
python run_experiment.py --exp pilot01 --order-seed 42 --sizes 256,512,1024 --kb 0,1 --repeats 3

# 可视化看板
python dashboard.py            # http://127.0.0.1:8000

# 知识库合并（人工 review 后把增量写回策略卡）
python rag.py updates
python rag.py merge --dry-run
python rag.py merge
python rag.py promote --dry-run
```

## 目录结构

| 路径 | 作用 |
|---|---|
| `async_eval.py` | 自动评测主循环（生成/沙箱/校验/画像/反馈） |
| `eval_logic.py` | 纯逻辑：耗时解析、best-so-far、结构化报错、反馈与落盘 schema |
| `validate.py` | 结果矩阵与 float64 参考比对（按尺寸校准容差） |
| `profiler.py` | ncu 画像解析（kernel-only 计时 + SM/DRAM/占用率/L2） |
| `roofline.py` | counter-free roofline 兜底瓶颈指纹 |
| `rag.py` | 策略卡加载/检索/注入/自蒸馏/合并 CLI |
| `dashboard.py` | 零依赖网页看板 |
| `run_experiment.py` | 批跑脚本（注入实验标签，归档 logs/runs/summary.csv） |
| `preflight.py` | 环境预检 |
| `tools/micro_bench_unroll.py` | loop-unrolling 微基准 |
| `baselines/` | 手写 C / PyTorch 基准（`baseline_C.c`、`baseline_torch.py`） |
| `legacy/` | 早期脚本（`auto_test.sh`、`test_api.py`、`test_concurrency.py`，已弃用，仅存档） |
| `knowledge/strategies/*.json` | 策略卡（curated） |
| `knowledge/candidates/` | 自蒸馏候选卡（gitignore，人工 review） |
| `results/` | 证据链落盘（gitignore） |
| `experiments/` | 批跑归档（gitignore） |

## 批跑结果与故障处理

- 每批选择新 `--exp`。已有 summary.csv 时拒绝覆盖。每完成一个条件的一次重复，原子更新一次汇总。用 `--order-seed 42` 按重复轮交错条件，省略则保留原分组顺序。这个种子只控制调度，不控制模型采样。
- `ok` 表示全部尺寸成功。完整的负样本记为 `failed` 并归档到 runs/，不会重抽。执行异常或结果缺损时移至 failed/ 并重试一次，连续异常记为 `skipped`，详情见 note 和日志。任一失败或跳过使批跑退出码为 1，参数错误或汇总已存在为 2。
- `model` 为请求别名，`response_models` 为记录到的返回模型集合。first 是第一次正确尝试，未必是第一轮。首个正确结果和最佳结果的来源分别为 `{尺寸}_first_source`、`{尺寸}_timing_source`。优先保留 NCU 结果，同源才比较耗时和计算加速比。旧数据不会自动重算。
- 看板直接读取每次运行目录下的尺寸 JSON，索引不完整也能显示。每轮源码保存在 attempts[].code，文件名是临时名称，最佳正确矩阵保存为 `results/{run_id}/{尺寸}_best.bin`。

## 测试

```bash
for f in test_*.py; do python "$f" || exit 1; done   # 仅运行根目录离线测试
python -m compileall .
```

## 安全说明

- `.env` 已 gitignore 且权限 600；仓库内无真实密钥。
- 沙箱容器默认 rw + root（`-v $(pwd):/app`），收集数据阶段保持现状；数据冻结后按报告 P1 #8 加固（`--read-only` + tmpfs 构建目录 + 非 root `--user`）。

## 文档

- `baselines/README.md`：手写基准说明
- `legacy/README.md`：早期脚本说明（已弃用）
- 内部路线/愿景文档不随公开仓库发布（仅本地保留）

## 许可证

MIT © 2026 Lorancehill。详见 `LICENSE`。
