# TASU-Stream v4 (`interleave-v1`) 实现说明与交接单

原分支（`edit_template`，基线提交 `9465d692c766159c638400ebd126401fcd9be185`）在已有 `Stream_v3.1/` 工作区内实现了 TASU-Stream v4（主实验 `V4-MFA`、等预算整句对照 `FULL` 与离线基线 `OFF`），协议版本为 `interleave-v1`。

## MFA_Delay 分支

历史配方和完整开发集复算步骤见 [REPRODUCE.md](REPRODUCE.md)。实际 960 h 作业用了四卡、每卡 4 句、累积 6 步。后文的八卡示例是另一种分配方式。

- D60 为主实验，D120 为对照。在原有 `torchrun ... phase-b/run_v4_train.py` 命令中分别加 `--mfa-delay-ms 60` 或 `--mfa-delay-ms 120`。默认 0。非零值只适用于 V4-MFA，续训必须沿用相同延后量。
- 训练将原词尾加上延后量，裁剪到音频末端，再按原有核心块边界归属。跨词子词沿用原有处理。原始 MFA 时间戳、模型输入、块长、右看和延迟计时基准不变。
- 在 `online/run_v4_eval.sh` 的八个位置参数之后追加 `--wait-bias 0.5`。该值仅加在非结束块的 WAIT 分数上，默认 0。推理无需 MFA 标签。两组统一用末步权重、四卡实时回放完整 dev-clean 和 dev-other，先比较词级可见延迟与 WER，再看 EOF 定稿延迟。
- D0 消融可单独传 `--dynamic-wait`。每次非结束块决策时，先屏蔽 WAIT 及特殊项，取普通文字前两名的分数差。差值 ≤ 1 时给 WAIT 加 1，否则加 0.5。它和固定偏置互斥，两个开关均只用于 V4-MFA。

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
| 在线推理 | `online/v4_session.py`, `online/npu_fast_qwen.py`, `online/run_v4_replay.py`, `online/verify_off_parity.py`, `online/run_v4_eval.sh` | 追加式 `Session` / `CachedDecoder` / `FastQwenStream`（偏移 `start_pos` 预填充 + `WaitOutputHead` + `torchair` GE 图编译）、逐块实时流式消费与异步日志（`committed_ms` / `visible_ms` / `consumer_ms` 分离）、原版 `[0,1,2,2]` `OFF-original`/`OFF-greedy` 与 6 级逐层等价校验 |
| 评测与选模 | `online/eval_v4.py` | 官方 WeNet WER（联调 `score.py`）、独立由音频长度反算分块/尾帧完整性校验、词级/块级/句级时延、模型额外等待块数 `d_j = e_j - a_j`、反拖延覆盖率、共同正确集、配对自助法置信区间与 `select-dev` 门控选模（禁止静默后端回退与跨切分配置漂移） |
| 回归测试 | `phase-b/test_v4_*.py`, `full-test-clean/driver/test_v4_acoustic.py`, `online/test_v4_*.py`, `online/test_eval_v4.py` | CPU 单元测试与全链回归测试 |

## 3. 实测验收记录（镜像 `hub.szaic.com/sjtu/sjtu_yukai-xiangrui.wang-tasu-smoke:v0.1.2`，Ascend 910B4-1）

1. **全量 CPU 单元测试（`bash phase-b/run_v4_pipeline.sh test`）**: **86/86 全部通过**（`phase-b/test_v4_*.py` 23/23、`full-test-clean/driver/test_v4_acoustic.py` 4/4、`online/test_*.py` 59/59，含 P1-1/P1-2/P1-4 及工程项 1–4 全部回归测试与既有 v3.1 回归测试，断点恢复 bit-exact 一致）。
2. **四句真实样例审计（`audit-pilot`）**: 连接昇腾真实 `train/multitask.jsonl`（281,240 句）、Kaldi `.ark` 真实音频与 `Qwen2TokenizerFast`，**4/4 通过（`status: "ok"`，`timing_coverage: 1.0`，`issues.jsonl` 为空，`apostrophe_normalized: 1`）**，对话头 `V4-MFA=43` 行、`FULL=23` 行，共 98 块（15 空块）、151 词、168 文本词元。
3. **步骤 0 + 步骤 2 真实权重数值验收与五路缓存等价性证明（`check --check-fast-ge`）**:
   - 分包不变性（`tiny`/`regular`/`random`/`all`）：块数、帧范围、压缩行数 100% 一致，最大概率差 `<= 3.98e-4`。
   - 无未来信息泄漏：`future_audio: equal`（`rtol=0, atol=0`），`future_sequence.max_abs_delta = 0.0`。
   - `npu_prompt_flash_attention` 校验：相对 fp32 参考注意力平均误差 `1.70e-4`（最大 `0.012`），因果性误差严格 `0.0`。
   - **已训练 10k `V4-MFA` 权重上的五路同历史 + 自由解码数值根因证明**（`full` / `recompute` / `native` / `fused-eager` / `fused-ge` 含 `append_token` 编译图路径）：
     - 编译图一致性：`fused-ge` vs `fused-eager` 最大偏差仅 `0.4375`（与 `native`/`recompute` 相对 `full` 的 `0.42–0.56` 同量级），证明 `torchair` GE 图与 `scatter_update_` 零实现错误。
     - 逐算子消融与 FP32 金标准比对（`5688-41232-0062`）：`FastQwenEngine` 与 `HF-bf16` 之间 `2.1–3.9` 最大偏差源于 `torch_npu.npu_rms_norm` 在 FP32 精度下完成 RMSNorm 权重乘法后再转 BF16，而 HF `Qwen2RMSNorm` 先截断 BF16 再乘权重；**以 FP32 整段前向为金标准时，`Fast-bf16`（max `2.1296` / mean `0.1030`）实际比 `HF-bf16`（max `3.3168` / mean `0.1329`）更接近精确 FP32 值**，关闭 `npu_rms_norm` 后偏差即回落至 `1.18`。
     - 门控结果：4 句全链 `0` 处高置信预测分歧（`margin > 0.5`）、`0` 处高置信 WAIT 决策分歧、`0` 处 EOS 决策分歧（唯一 2 处 WAIT 边界翻转均为 FP32 差值 `0.0002` / `0.26` 的极近贴边，且在 `pos=54` 处 `fused-ge` 与 FP32 及真值标签 `' the'` 一致），自由解码 4/4 `final_text` 与 `final_text_ids` 100% 一致。
4. **P1-3 离线 `OFF` 基线 6 级逐层等价校验（`online/verify_off_parity.py`，32 句真实语音）**:
   - 修复原 `SenseVoiceSmall` 字典映射（`lid_dict["en"]=4, textnorm_dict["woitn"]=15`）与 `WavFrontend(dither=1.0)` 差异，严格对齐 `Multitask/model/ps-slm.py` 任务前缀 `[0, 1, 2, 2]` 与推理期 `dither=0.0`，并同时支持 `OFF-original`（`--num-beams 4`）与 `OFF-greedy`（`--num-beams 1`）。
   - 32 句全链 6 级（特征、编码器输出、CTC 后验、PSD 压缩后验、投影层输出、Qwen 首词元分数）最大绝对差均为 **`0.0`**，`top1_mismatches = 0`（`OFF_PARITY_OK`）。
5. **步骤 3 单卡/八卡 HCCL DDP 冒烟与断点恢复**:
   - 单卡双分支（`V4-MFA` / `FULL`）2 步更新、`projector`/`lora`/`control` 全部更新（含步骤 1 `lora_A`）、冻结基座不变、`RELOAD_OK 2`（`rtol=0, atol=0`）。
   - 八卡 HCCL DDP 断点恢复（`v4-ddp8-cont` vs `v4-ddp8-res`）：`no_sync()` 梯度累计与全局有效词元归一化验证通过，步骤 1 梯度范数逐比特一致（`49.957653`），步骤 2 受跨进程 NPU `lora_dropout=0.05` 随机数影响相对偏差 `0.06%`。
6. **步骤 4 32 句过拟合与三后端回放（`runs/v4-overfit32-20261215`，30 epochs = 120 步）**:
   - `native_unpaced` 与 8 卡 `fused_ge_paced` 均达到完全一致的 **0.0916% WER（1,091/1,092，S=0 D=1 I=0，610 块块级 `text_ids` 0 分歧，0 异常，`raw_eos_hit_rate = 1.0`）**。
7. **步骤 5 10k 分层短跑对照（`runs/v4-shortrun10k-{mfa,full}-seed42`，2 epochs = 210 步，70.51 小时）**:
   - `V4-MFA` 10k 终值损失 `0.3696`（`text=0.4512, wait=0.2360, eos=0.0199`），峰值显存 `14.39 GB`，7.31 s/step；`FULL` 10k 终值损失 `0.0449`，峰值显存 `12.16 GB`，7.11 s/step。
   - `V4-MFA` 10k `dev-clean` 无节拍实测：**WER = 5.7957%**（51,713/54,402，S=2,317 D=372 I=464），`decode_failures = 0`，`raw_eos_hit_rate = 1.0`（2,703/2,703），`last_chunk_word_rate = 2.38%`，`model_wait_ms` P50 = `0.0 ms` / P90 = `184.0 ms` / P95 = `660.0 ms` / Max = `660.0 ms`（零词拖延超过 1 块）。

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
- **已证明的 Kaldi `.ark` 尾部截断（1/15/16 采样点，≤ 1 ms）**：跨全部 7 切分共有 8,031 句（训练 7,746 + 开发/测试 285）在 `yangyi` Kaldi `.ark` 中比原始 LibriSpeech `.flac` 少 1、15 或 16 个采样点且 `decoded_num_samples % 16 == 0`。对训练与测试归档三类差值抽样比对原始 `.flac` 波形，**前缀 int16 SHA-256 在 shift=0 处 100% 逐比特一致**（起始时间轴零偏移、无重采样）。`v4_data.py` 仅严格放行已观测集合 `diff in {1, 15, 16}` 且 `decoded % 16 == 0`（并支持 `--trim-proof-manifest` 逐句绑定前缀哈希）记录 `audio_transform.type="proven_trailing_trim"`（在 229 条末词触尾句上留存 `orig_end_ms` 收口 1 ms）；任何其它未证明差值（如 7 采样点）一律严格拒绝。
- **全语料序列长度上界**：全部 7 切分 `cross_word_tokens=0`，每块最大词元数 `max_delta_tokens=13`（远小于默认上限 32），`V4-MFA` 单句最大序列上界 `853` 行（远小于默认缓存上限 8,192）。

执行 `bash phase-b/run_v4_pipeline.sh audit-full <MFA_DIR> runs/<audit_id> 10000 --allow-missing-train-manifest 1 --workers 32` 即可一键复现全量 7 切分审计、`pilot32.jsonl` 与分层短跑子集生成。

## 5. 训练与评测校验

- 每次 `check` 使用新的运行编号。检查已有权重用 `--check-snapshot`，同时传 `--check-fast-ge` 才会验证编译后的单词元路径。检查拒绝零样本、非有限偏差和超限结果。已有实验的 `manifest.json` 与 `config.yaml` 受保护。
- V4-MFA 的 `train` 命令可以在全部位置参数之后追加 `--pre-check`。主进程用首条训练样本检查初始权重的无缓存和原生缓存分数，再把结果广播到所有训练进程。失败时不会更新参数。图模式验收仍需单独执行。
- `audit-full` 加 `--trim-proof-manifest proofs.jsonl` 后，对每条有尾部截断的音频核对唯一 `key`、`mfa_num_samples`、`decoded_num_samples`、显式零偏移 `start_shift_samples` 和 `prefix_sha256`。摘要取原始 FLAC 解码后前 `decoded_num_samples` 个采样点的小端单声道 int16 字节，不含文件头。程序重算当前音频摘要并比较。缺证或不匹配的训练条目排除，评测条目保留 WER 并排除时间统计。未提供证明清单时沿用旧长度规则，用 `verification=observed_length_rule` 标记，不能视作逐句哈希验证。
- FULL/OFF 回放可以显式追加 `--repeat-guard`。检测周期 1 到 8 个词元、至少 4 次循环且覆盖至少 12 个词元的重复后缀。贪心路径立即停止，束搜索仅在全部活跃束均循环时提前停止。循环输出保留原文并以 `repeated_token_loop` 计入失败和 WER。默认关闭，保护组请使用独立输出目录。V4-MFA 不启用此选项。
- `stream_v4_utterance` 可传同步 `publish(kind, delta_text, text)`。返回时记录可见时间，之后才调用日志回调 `on_event`。未传同步回调时，时间只代表应用内接收。异步渲染须由调用方自行确认完成时刻。

## 6. 常用命令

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
