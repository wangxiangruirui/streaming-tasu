# TASU-Stream v4 (`interleave-v1`) 实现说明与交接单

本分支（`edit_template`，基线提交 `9465d692c766159c638400ebd126401fcd9be185`）在已有 `Stream_v3.1/` 工作区内实现了 TASU-Stream v4（主实验 `V4-MFA`、等预算整句对照 `FULL` 与离线基线 `OFF`），协议版本为 `interleave-v1`。

## 1. 核心协议与初始化约束

- **协议版本**: `interleave-v1`
- **声学前端**: 冻结非蒸馏 SenseVoice v3.1 e32（`full-test-clean/assets/best_streaming_ctc.pt`，已核验 SHA-256 `fc4a2a75fe0f12a28d2c34cdb5b4aa1b15dd3d04cecdc73804d48ed52f69c351`），`C=11`（660 ms 主体）、`R=1`（右看 1 帧）、左历史下限 30 帧，严格冻结且保持 `eval()`。
- **初始化防泄漏**: 投影层严格从公开 `half_audio_finetuned/pytorch_model.bin` 的 `encoder_projector.*`（`25055 -> 2048 -> 1536`，fp32）加载并校验权重形状；Qwen 从原始 `Qwen2.5-1.5B-Instruct`（bf16，冻结主体）加载并挂载全新 LoRA（`r=16, alpha=32, dropout=0.05`，挂载 `q/k/v/o/up/gate/down_proj`）。显式拒绝加载任何 Phase B 训练产物（`run_blank*`、`projector.pt`、`adapter_model`、`trainer_state.pt`、`wait_control.json`）。
- **控制参数（仅 `V4-MFA`）**:
  - `<|chunk_end|>`：独立可训练输入向量（fp32，语义均值初始化并缩放到常用词元中位范数），标签忽略。
  - `<|audio_end|>`：独立可训练输入向量（fp32，同上），标签忽略。
  - `<|wait|>`：独立可训练输入向量（由 `<|im_end|>` 输入行复制）+ 独立可训练输出权重行 `WaitOutputHead.wait_row`（由 `<|im_end|>` 输出行复制），占用未使用的填充词表行（在 Qwen2.5-1.5B-Instruct 中为 `151666`，与 `<speech>=151665`、`EOS=151645`、`PAD=151643` 严格隔离），每块监督一次。
  - `<|im_end|>`（EOS）：复用原有结束符，在 `<|audio_end|>` 之后监督一次。
- **块内压缩**: 逐块独立调用 `psd_with_compressed_blank(blank_id=0, blank_threshold=0.90, min_blank_run=3, keep_trailing_blank=True)`，不跨块合并，记录 `boundary_repeat` 与 `blank_rows`。
- **数据撇号对齐发现**: 实测昇腾共享存储上的 `tasu-reproduction/data/librispeech/train/multitask.jsonl`（281,240 句）与 `phase-a/data/dev-other/multitask.jsonl`（2,864 句）字符集仅含空格和 `A-Z`（英文撇号已剥离，如 `DAY'S -> DAYS`、`DON'T -> DONT`），而官方 LibriSpeech / MFA 词级对齐保留了撇号。`phase-b/v4_data.py` 已显式支持仅限撇号差异的受限映射（保留清单原始 `target` 不变，在 `audit.json` 透明计数 `apostrophe_normalized`，任何真实词差异仍严格拒绝）。
- **`V4-MFA` 与 `FULL` 差异**: 两者共享完全相同的声学前端、逐块压缩、初始化权重、数据顺序、优化器（AdamW + 全局有效监督词元归一化 + 余弦退火）与贪心解码；仅模板（交错 vs 单轮串接）、上下文可见性（逐块因果 vs 整句）与控制参数（4 个控制张量 + 每块 WAIT 监督 vs 仅句末 EOS）不同。

## 2. 模块与文件索引

| 模块 | 文件 | 职责 |
|---|---|---|
| 声学驱动 | `full-test-clean/driver/tasu_v31_acoustic.py` | 逐块提交计划、`AcousticBlock`、`posterior_blocks`（支持 logits/log_probs 与有限性校验）、`AcousticStream`、`reference_batch` 与 SHA-256 校验 |
| 数据与归块 | `phase-b/v4_data.py`, `phase-b/v4_pilot.json` | MFA 词尾归块（660 ms）、整句一次性分词与词元归属、撇号受限对齐、7 切分审计、32 句 pilot 与分层短跑子集、`IndexedManifest` |
| 模型与模板 | `phase-b/v4_model.py` | `Interleaved`（`V4-MFA` / `FULL` / `OFF`）、控制参数与诊断、Phase B 防泄漏保护、LoRA 合并 |
| 校验与清单 | `phase-b/v4_manifest.py`, `phase-b/v4_checks.py` | `RunManifest`、`config.yaml`、`commands.txt`、真实样本分包不变性 / 无未来泄漏 / 缓存等价数值验收 |
| 训练与入口 | `phase-b/v4_train.py`, `phase-b/run_v4_train.py`, `phase-b/run_v4_pipeline.sh` | 全局有效词元归一化 DDP、int64 精确样本计数、原子断点保存与重载 bit-exact 校验、步骤 0–6 统一启动脚本 |
| 在线推理 | `online/v4_session.py`, `online/npu_fast_qwen.py`, `online/run_v4_replay.py`, `online/run_v4_eval.sh` | 追加式 `Session` / `CachedDecoder` / `FastQwenStream`（偏移 `start_pos` 预填充 + `WaitOutputHead` + `torchair` GE 图编译）、`V4-MFA`/`FULL`/`OFF` 回放与 `--demo` 轨迹检查 |
| 评测与选模 | `online/eval_v4.py` | 官方 WeNet WER（联调 `score.py`）、词级/块级/句级时延、反拖延覆盖率、共同正确集、配对自助法置信区间与 `select-dev` 门控选模 |
| 回归测试 | `phase-b/test_v4_*.py`, `full-test-clean/driver/test_v4_acoustic.py`, `online/test_v4_*.py`, `online/test_eval_v4.py` | CPU 单元测试与全链回归测试 |

## 3. 实测验收记录（镜像 `hub.szaic.com/sjtu/sjtu_yukai-xiangrui.wang-tasu-smoke:v0.1.2`，Ascend 910B4-1）

1. **全量 CPU 单元测试（`bash phase-b/run_v4_pipeline.sh test`）**: **79/79 全部通过**（`phase-b/test_v4_*.py` 18/18、`full-test-clean/driver/test_v4_acoustic.py` 4/4、`online/test_*.py` 57/57，含既有 v3.1 全部回归测试，断点恢复 bit-exact 一致）。
2. **四句真实样例审计（`audit-pilot`）**: 连接昇腾真实 `train/multitask.jsonl`（281,240 句）、Kaldi `.ark` 真实音频与 `Qwen2TokenizerFast`，**4/4 通过（`status: "ok"`，`timing_coverage: 1.0`，`issues.jsonl` 为空，`apostrophe_normalized: 1`）**，对话头 `V4-MFA=43` 行、`FULL=23` 行，共 98 块（15 空块）、151 词、168 文本词元。
3. **步骤 0 + 步骤 2 真实权重数值验收（`check --check-count 2 --check-fast`）**:
   - 分包不变性（`tiny`/`regular`/`random`/`all`）：块数、帧范围、压缩行数 100% 一致，最大概率差 `<= 3.98e-4`。
   - 无未来信息泄漏：`future_audio: equal`（`rtol=0, atol=0`），`future_sequence.max_abs_delta = 0.0`。
   - `npu_prompt_flash_attention` 校验：相对 fp32 参考注意力平均误差 `1.70e-4`（最大 `0.012`），因果性误差严格 `0.0`。
4. **步骤 3 双分支 NPU 冒烟（`smoke`）**:
   - `V4-MFA` 2 步训练：损失 `2.464 -> 2.206`，`projector`/`lora`/`control` 全部更新（含步骤 1 `lora_A` 更新），冻结基座不变，`RELOAD_OK 2`（`rtol=0, atol=0`），峰值显存 8.7 GB，0.97 s/step。
   - `FULL` 2 步训练：损失 `0.468 -> 0.133`，`RELOAD_OK 2`，峰值显存 7.7 GB，0.93 s/step；回放 4 句即达 **1.3245% WER（149/151，官方 `score.py` 一致，0 异常）**。
5. **步骤 4 四句真实过拟合与三后端回放（30 步）**:
   - `native`、`fused-eager`（RTF = `0.422`）与 `fused-ge`（`torchair` GE 图编译 + `WaitOutputHead`，RTF = `0.386`）三个后端在完全使用模型自回归历史的在线逐块解码中全部达到 **0.0000% WER（151/151，官方 `score.py` 一致）、0 异常、`raw_eos_hit_rate = 1.0`、`empty_block_rate = {empty: 1.0, speech: 0.0}`**。
   - 样例 `8422-283572-0028` 实测轨迹完整复现方案第 3.4 节预期：第 9 块输出 `' so i'` + `wait`，第 10 块（跨块词 `supposed` 进行中）输出 `''` + `wait`，第 11 块输出 `' supposed'` + `wait`，第 12 块输出 `' said mother'` + `wait`，句末 `AUDIO_END` 正常 `EOS` 收束。

## 4. 全量 MFA 对齐数据状态

全量 7 份 MFA 词级对齐文件（561 MB）已通过 `dcsync` 传入昇腾共享存储 `/aistor/sjtu/hpc_stor01/home/wangxiangrui/tasu-reproduction/data/librispeech-word-timestamps-v1/json/`，7 份文件 SHA-256 全部通过 `v4_data.py --inspect` 核验：

| 切分 | 句数 | 词数 | 实测 SHA-256（与预期一致） |
|---|---:|---:|---|
| `train-clean-100.json` | 28,539 | 990,101 | `53d99d6af899742daeaaa3ff9b2cb8749d8e07e38d525ed4a1852f6c2ae8bb40` |
| `train-clean-360.json` | 104,014 | 3,595,494 | `66e90db291fc6040f41c040169894727354a472b71aeb37c01fbb5cd1cf2c374` |
| `train-other-500.json` | 148,688 | 4,817,960 | `cc4b5d223d9d67c5377dade7a7d8b367a16f54294f05aa9f14880686f9cfa2d5` |
| `dev-clean.json` | 2,703 | 54,402 | `8fcd594bb09cdc6724d841f372cd531866540274beab38f4f1bd6cf79deefcf2` |
| `dev-other.json` | 2,864 | 50,948 | `6914a22be97efb1e3ad56d087bff1689d4933b255a66fec590637244df41a423` |
| `test-clean.json` | 2,620 | 52,576 | `fd1aaed5e0e7d67ba587f0c117fe23e8e59f3ff023f694d3677bee050b357393` |
| `test-other.json` | 2,939 | 52,343 | `c9cb50c57223a2120f053d9155bc504ac203ea183213aa0c2dd6452e538be32e` |

全量 7 切分（292,367 句）实测审计发现并按方案第 3.2 节逐项留痕：
- **清单键对齐**：四个评测集（`dev-clean` 2,703 / `dev-other` 2,864 / `test-clean` 2,620 / `test-other` 2,939）与训练集清单（281,240 句）均实现 0 条缺对齐（`missing_alignment=0`）；仅 `train-other-500` 中存在 1 条 MFA 独有异常句 `5280-204997-0049`（68 字符无空格长串，不在昇腾训练清单内），需显式传 `--allow-missing-train-manifest 1` 放行并在 `issues.jsonl` 标明 `excluded_from_training=true`。
- **已证明的 Kaldi `.ark` 尾部截断（1/15/16 采样点，≤ 1 ms）**：跨全部 7 切分共有 8,031 句（训练 7,746 + 开发/测试 285）在 `yangyi` Kaldi `.ark` 中比原始 LibriSpeech `.flac` 少 1、15 或 16 个采样点且 `decoded_num_samples % 16 == 0`。对训练与测试归档三类差值抽样比对原始 `.flac` 波形，**前缀 int16 SHA-256 在 shift=0 处 100% 逐比特一致**（起始时间轴零偏移、无重采样）。`v4_data.py` 仅对 `0 < mfa - decoded <= 16` 且 `decoded % 16 == 0` 的样本记录 `audio_transform.type="proven_trailing_trim"`（并在末词恰触及被截 1 ms 尾窗的 229 句上记录 `orig_end_ms` 并收口 1 ms）；任何未证明的长度偏差仍严格拒绝。
- **全语料序列长度上界**：全部 7 切分 `cross_word_tokens=0`，每块最大词元数 `max_delta_tokens=13`（远小于默认上限 32），`V4-MFA` 单句最大序列上界 `853` 行（远小于默认缓存上限 8,192）。

执行 `bash phase-b/run_v4_pipeline.sh audit-full <MFA_DIR> runs/<audit_id> 10000 --allow-missing-train-manifest 1 --workers 32` 即可一键复现全量 7 切分审计、`pilot32.jsonl` 与分层短跑子集生成。

## 5. 常用命令

```bash
# 1. 全量 CPU 单元测试（含 v4 新测试与 v3.1 既有回归测试）
bash phase-b/run_v4_pipeline.sh test

# 2. 四句真实样本审计
bash phase-b/run_v4_pipeline.sh audit-pilot runs/v4-pilot-audit

# 3. 步骤 0 + 步骤 2 真实权重声学与缓存等价验收（含 FastQwenEngine）
bash phase-b/run_v4_pipeline.sh check v4-check-001 runs/v4-pilot-audit/train.jsonl --check-fast

# 4. 步骤 3 单卡冒烟（2 步更新、梯度/冻结检查、断点重载 bit-exact 校验、模型历史回放）
bash phase-b/run_v4_pipeline.sh smoke v4-smoke-001 runs/v4-pilot-audit/train.jsonl V4-MFA

# 5. 步骤 4 32 句过拟合
bash phase-b/run_v4_pipeline.sh overfit32 v4-overfit32-001 runs/<audit_id>/pilot32.jsonl 30

# 6. 步骤 5/6 多卡 DDP 训练（V4-MFA 与 FULL 同预算对照）
bash phase-b/run_v4_pipeline.sh train v4-mfa-c11r1-seed42 runs/<audit_id>/train.jsonl V4-MFA 8 4 3 2 200 750
bash phase-b/run_v4_pipeline.sh train v4-full-c11r1-seed42 runs/<audit_id>/train.jsonl FULL 8 4 3 2 200 750

# 7. 在线回放与轨迹演示（支持 native / reference / fused-eager / fused-ge）
python online/run_v4_replay.py --mode V4-MFA \
  --manifest runs/v4-pilot-audit/train.jsonl \
  --snapshot runs/v4-smoke-001/checkpoints/step-00000002 \
  --backend fused-ge --output runs/v4-smoke-001/eval/pilot_events.jsonl --demo

# 8. 分片在线评测、官方 WeNet WER 校验与开发集门控选模
bash online/run_v4_eval.sh V4-MFA <DEV_JSONL> runs/<run_id>/eval/dev-clean runs/<run_id>/checkpoints/step-00000750 4 fused-ge 1
python online/eval_v4.py select-dev --help
```
