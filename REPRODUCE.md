# 复核 TASU 流式化结果

从仓库根目录执行。按手头已有的材料选择入口。下文的 `runs/` 均相对于本仓库，原工作区为 `~/ps-slm/Stream_v3.1`。

| 现有材料 | 入口 | 能核对的内容 |
|---|---|---|
| 昇腾原始 `runs/` 存档 | `python repro/report.py --archive` | 16 份完整开发集结果、误差分解、WAIT 消融和配对分析 |
| 训练权重、依赖、清单 | [校验输入](#inputs) | 原始 SHA-256、训练配方、步数以及权重与评测的对应关系 |
| 音频、清单和单个检查点 | [仅回放](#evaluate) | 重新解码、官方评分和当前硬件上的延迟 |
| 原始模型与数据 | [训练](#train) | 从相同初始化和数据重训六组配置 |

Git 保存源代码、配方和[校验清单](repro/lock.json)。原始音频、项目词对齐、模型权重、程序运行时及逐句存档需要另行准备。权重哈希用于识别**已有**检查点。重新训练的权重、识别结果及墙钟延迟可能随数值精度、硬件与负载变化。D60 和 D120 仅有完整开发集结果。历史 test 表中的 v4 使用 D0。

<a id="archive"></a>

## 1. 用 CPU 复核原始存档

仅需 Python 3.10 及以上的标准库。`report.py` 从 `score/` 下的 `summary.json`、`events.jsonl`、`utterances.jsonl`、`words.jsonl` 读取结果。开发集的对齐清单也需要保留。命令不执行模型推理或调度操作。

```bash
set -euo pipefail
AUDIT="$PWD/runs/v4-mfa-audit-20261215-full"
python repro/verify.py --audit "$AUDIT" --archive
python repro/verify.py --phase-b phase-b/run_blank_lora_e2/best
python repro/report.py --archive
```

第一条校验命令会读取六个 `weights.pt` 实文件。只持有评分产物和两份 dev 清单时可单独跑最后一条命令。`--archive` 使用 [ARCHIVE](repro/report.py) 中的历史目录布局和锁定的检查点指纹。脚本只向标准输出打印 JSON。新结果使用第 5 节的显式目录参数。

| 名称 | 原训练提交 | 实际配置 | 检查点 SHA-256 前 12 位 |
|---|---|---|---|
| `d0` | `33d5603` | 960 h，原词尾，固定 β = 0.5 | `9327b530f948` |
| `d60` | `a82f70d` | 960 h，延后 60 ms，固定 β = 0.5 | `9c3a9faef19c` |
| `d120` | `a82f70d` | 960 h，延后 120 ms，固定 β = 0.5 | `eb5accdfbd21` |
| `full` | `fa1b17f` 加原作业封装 | 960 h，同预算整句贪心 | `1a507833cc36` |
| `mfa10k` | `2ea2e8c` | 10,000 句，原词尾，β = 0 | `6915e357722d` |
| `full10k` | `2ea2e8c` | 10,000 句，整句贪心 | `45f0a0b359cf` |

`raw` 和 `dynamic` 共用 `d0` 权重。10k 两组回放的提交为 `a310262`。原 960 h FULL 的 `runs/ctx4-20261218-a/bin/pipeline.py` 调用 `train.py` 时设 `CTX_LABEL=base`，回放时设 `CTX_POLICY=whole`。这两项对应标准入口的 `--experiment FULL`、零延后和整句解码。[dev.sh](repro/dev.sh) 复用原参数与当前仓库的训练、回放入口，省去当时生成的训练器副本、调度、保卡和实验选择代码。

<a id="inputs"></a>

## 2. 恢复环境和前端

### 昇腾运行环境

D60 运行记录为 Ascend 910B4-1、Python 3.10.15、PyTorch 2.5.1、torch_npu 2.5.1.dev20250226、Transformers 4.49.0、PEFT 0.14.0。保留匹配的昇腾运行环境及图编译依赖。原目录结构为 `~/ps-slm/{Stream,Stream_v3.1,Multitask}` 和 `~/tasu-reproduction`，上游 [ps-slm 固定版本](https://github.com/PigeonDan1/ps-slm/tree/00757c8c1a3a3a3c0dca62d9658e60a36bcc3341)。

```bash
export REPRO="$HOME/tasu-reproduction"
bash link_dependencies.sh "$HOME/ps-slm/Stream"
```

链接脚本负责 `full-test-clean/{runtime,data,offline-archived}` 与 `phase-a/data`。`full-test-clean/runtime/Multitask` 要包含上游的模型代码、`clean_marks.py`、`utils/wenet_compute_cer.py`。复现入口使用从集群 `bench-tools/score.py` 提取的 [WER 评分器](repro/score.py)，保留逐项覆盖检查、官方清洗和 WeNet `--char=1`，不裁剪重复尾巴。原评分器哈希也收录在锁文件中。

基础模型目录默认为 `/aistor/sjtu/hpc_stor01/home/yangyi/model/{SenseVoiceSmall,Qwen2.5-1.5B-Instruct}`。公开投影层位于 `$REPRO/ckpt/half_audio_finetuned/pytorch_model.bin`。缺少投影层时可从[发布版本](https://huggingface.co/yyy1421129/ps-slm/tree/f97224d020ebb9c51fb71f3c4c1c70beff2cd90a)取得。

```bash
hf download yyy1421129/ps-slm half_audio_finetuned/pytorch_model.bin \
  --revision f97224d020ebb9c51fb71f3c4c1c70beff2cd90a --local-dir "$REPRO/ckpt"
```

### 流式 SenseVoice 从哪里来

原前端是未蒸馏的 SenseVoiceSmall v3.1。[独立训练仓库](https://github.com/wangxiangruirui/sensevoice-streaming/tree/3fd6df7fd3f6a33202469094f9264565979b09d8/v3/streaming)保留了训练和选模入口。已有归档 `best_streaming_ctc.pt` 时可直接挂到 `full-test-clean/assets/best_streaming_ctc.pt` 并运行下方校验。

从头训练前端时，先按该仓库的 [README](https://github.com/wangxiangruirui/sensevoice-streaming/blob/3fd6df7fd3f6a33202469094f9264565979b09d8/v3/streaming/README.md) 准备单机八卡 GPU 环境、官方 `assets/SenseVoiceSmall`、`LIBRISPEECH_ROOT` 与 `SV_TIMESTAMP_DIR`。以下命令在该仓库根目录中执行。它包含该前端自己的评测流程，与 TASU 的昇腾开发集作业分开运行。

```bash
git rev-parse HEAD  # 3fd6df7fd3f6a33202469094f9264565979b09d8
python prepare_tokens.py assets/SenseVoiceSmall
python data/build_manifest.py --out-dir data
bash v3/streaming/run.sh
sha256sum runs/streaming/best_streaming_ctc.pt
```

两阶段分别为 24 轮和 8 轮。以开发集 18 个配置的平均词错误率选模，原实验第一阶段选中 `avg_cooldown`，第二阶段选中 `e32`。取最终导出的 `runs/streaming/best_streaming_ctc.pt`。原模型完整指纹见 [recipe.json](full-test-clean/assets/recipe.json)，训练参数见 [training_recipe.json](full-test-clean/assets/training_recipe.json)。重新训练选出的权重若不同，应单列新前端实验。原始 TASU 代码校验固定的声学指纹。

回到 TASU 仓库，执行 `python repro/verify.py --sources`，校验声学权重、官方词表及归一化文件、Qwen 配置与权重、公开投影、两份开发集原始清单和官方评分脚本。

<a id="audit"></a>

## 3. 固定清单和恢复旧格式

[数据脚本](phase-b/v4_data.py) 的 `EXPECTED` 固定了 7 份 `librispeech-word-timestamps-v1/json/<subset>.json` 的行数、词数和 SHA-256。它们是项目用 Montreal Forced Aligner（MFA，蒙特利尔强制对齐器）生成、对合并词做过音素级修复的版本。清单还依赖 `$REPRO/data/librispeech/train/multitask.jsonl`、`phase-a/data/dev-{clean,other}/multitask.jsonl`、`full-test-clean/data/multitask.jsonl`、`$REPRO/data/test-other-full/multitask.jsonl` 及其指向的音频。`audit-full` 将七个切分分别审计。训练仅使用三个训练切分，开发集回放只读两个 dev 切分。

已有原始审计产物时仅需 `python repro/verify.py --audit "$AUDIT"`。若需在同一数据布局下重建，指定两个全新目录。当前审计代码会在部分行的 `audio_transform` 下多写 `verification`，这会改变文件字节和续训校验值。

```bash
set -euo pipefail
MFA_DIR="$HOME/tasu-reproduction/data/librispeech-word-timestamps-v1/json"
RAW="$PWD/runs/rebuild-audit"
AUDIT="$PWD/runs/rebuild-locked"
bash phase-b/run_v4_pipeline.sh audit-full "$MFA_DIR" "$RAW" 10000 \
  --allow-missing-train-manifest 1 --workers 32
python repro/verify.py --audit "$RAW" --restore-to "$AUDIT"
python repro/verify.py --audit "$AUDIT"
```

确认 `$RAW/audit.json` 中训练总数为 281,240，`issues.jsonl` 中唯一排除项是 `train-other-500/5280-204997-0049`。`--restore-to` 只在新目录导出 `train.jsonl`、`shortrun_10000.jsonl` 和两份 dev 文件。它仅移除旧版没有的 `observed_length_rule` 标记，保留原始审计目录，并拒绝丢弃 PCM 校验证据。四个输出都与锁文件逐字节一致才发布。音频路径、行序、标签或分词不同都会导致校验失败。数据迁移改变绝对路径时，可走[标准训练入口](phase-b/run_v4_train.py)建立新实验并保留新指纹。

<a id="train"></a>

## 4. 按历史预算训练

[dev.sh](repro/dev.sh) 在已分配的计算节点运行，不申请卡。`--dry-run` 只打印命令。每次使用新运行名。脚本在训练前检查输入，训练后验证清单、配置、步数、累计句数和权重文件。独立作业均从相同的公开投影初始化，v4 不加载 v3.1 Phase B 的适配器。

```bash
set -euo pipefail
AUDIT="$PWD/runs/v4-mfa-audit-20261215-full"
bash repro/dev.sh --dry-run train full "$AUDIT" review-full
bash repro/dev.sh train d60 "$AUDIT" review-d60
```

| 可替换的训练名 | 卡数 × 每卡句数 × 累积 | 轮次 / 步数 | 预热 / 存档间隔 |
|---|---|---|---|
| `d0`、`d60`、`d120`、`full` | 4 × 4 × 6 | 2 / 5,860 | 200 / 750 |
| `mfa10k`、`full10k` | 8 × 4 × 3 | 2 / 210 | 20 / 105 |

随机种子均为 42。960 h 流式组保留 `--pre-check`，整句组和历史 10k 组沿用原参数。新检查点位于 `runs/<运行名>/checkpoints/step-00005860`，10k 对应 `step-00000210`。断点续训沿用原运行配置并使用标准训练器的 `--resume`。

<a id="evaluate"></a>

## 5. 回放与重算开发集对照

`eval` 参数依次是实验名、审计目录、检查点目录和不存在的新输出目录。四卡回放使用 `fused-ge`、实时送包、单分片预热 1 句。10k 配方使用八卡。只运行希望复核的行。示例读取历史检查点，若第 4 节已重训，可将 `D60` 换成 `$PWD/runs/review-d60/checkpoints/step-00005860`。

```bash
set -euo pipefail
AUDIT="$PWD/runs/v4-mfa-audit-20261215-full"
D0="$PWD/runs/v4-step6-4n-20261216-1757-mfa/checkpoints/step-00005860"
D60="$PWD/runs/mfa-delay-20261218-d60-mfa/checkpoints/step-00005860"
D120="$PWD/runs/mfa-delay-20261218-d120-mfa/checkpoints/step-00005860"
FULL="$PWD/runs/ctx4-20261218-a/models/ctx4-20261218-a-full960/checkpoints/step-00005860"
OUT="$PWD/runs/review-dev"
mkdir "$OUT"
bash repro/dev.sh eval d60     "$AUDIT" "$D60"  "$OUT/d60"
bash repro/dev.sh eval d0      "$AUDIT" "$D0"   "$OUT/d0"
bash repro/dev.sh eval d120    "$AUDIT" "$D120" "$OUT/d120"
bash repro/dev.sh eval full    "$AUDIT" "$FULL" "$OUT/full"
bash repro/dev.sh eval raw     "$AUDIT" "$D0"   "$OUT/raw"
bash repro/dev.sh eval dynamic "$AUDIT" "$D0"   "$OUT/dynamic"
python repro/report.py --audit "$AUDIT" --d0 "$OUT/d0" --d60 "$OUT/d60" \
  --d120 "$OUT/d120" --full "$OUT/full" --raw "$OUT/raw" --dynamic "$OUT/dynamic"
```

只跑了部分实验时只传对应目录。10k 配对使用 `--mfa10k <目录> --full10k <目录>`。每个目录下为 `dev-clean/score` 和 `dev-other/score`。标准回放入口也可直接使用 `--dynamic-wait`，与 `--wait-bias` 互斥。D60 / D120 的训练延后量已体现在权重中，回放时无需再加。

### 如何读报告

- `models.<名称>.pooled` 汇总两个切分的错误数和参考词数。分母为 105,350 词，保留失败句。960 h FULL 的原始记录中有 1 句失败，10k FULL 有 2 句。新结果请先查看 `failures`。脚本会拒绝缺句、未实时送包、后端回退、混用检查点、评分与官方不一致等情况。
- `models.<名称>.<切分>` 保留可见延迟、EOF 定稿、排队时间、覆盖率和相对原始词尾的等待块数。`strict_prefix` 统计长度至少为 2 且为参考词严格前缀的替换。D0、D60、D120、FULL 的合计分别为 725、628、512、416。
- `paired` 调用 [paired_wer](online/eval_v4.py)，方向为前者减后者，单位为百分点。种子 42，960 h 重采样 2,000 次，10k 沿用原作业的 1,000 次。`d60_minus_d0.common_words` 按切分、录音和参考词序号配对并核对词尾。共同正确词 98,764 个，提前 / 同块 / 晚一块为 65 / 93,791 / 4,908，平均可见延迟变化 +24.5 ms。
- `dynamic` 复用原 `policies.py::apply_bias`。非排空块每次决策屏蔽特殊项和 WAIT 后，普通文字前两名分差 ≤ 1 时 β = 1，其他情况 β = 0.5。排空块无偏置。`excluding_screen` 按原 `pipeline.py::prepare` 的顺序共用种子 42，按时长分 8 层、每层 32 句，每个切分 256 句，核对历史筛选 ID 的哈希后剔除。剩余 5,055 句上固定 / 动态为 6.6172% / 6.6183%，全开发集为 6.6407% / 6.6312%。

### 从逐块事件重新评分

如需独立复查归档统计，给评分器一个新输出目录。以下示例读取 D60 的 dev-clean，不做模型推理。校验累计词元需要本地 Qwen 分词器。

```bash
python online/eval_v4.py --mode V4-MFA --manifest "$AUDIT/dev-clean.jsonl" \
  --official-manifest phase-a/data/dev-clean/multitask.jsonl \
  --events runs/mfa-delay-20261218-d60/mfa-dev-clean-paced/score/events.jsonl \
  --tokenizer /aistor/sjtu/hpc_stor01/home/yangyi/model/Qwen2.5-1.5B-Instruct \
  --score-py repro/score.py --output-dir runs/review-rescore-clean
```

## 6. 历史结果如何对应

历史基线与开发集选型分开。以下涉及 test 的命令仅用于复核已冻结的历史实验，不包含在 `dev.sh` 或 `report.py` 中。

- **离线 TASU** 使用公开 `half_audio_finetuned` 和上游推理，原始存档为 `$REPRO/runs/table4-metrics/half_audio_finetuned-test-{clean,other}`。用下方命令从原始预测核对官方清洗后的 WER。`OFF` 是仓库内的离线对照入口，论文表格的本地复现值取自上述存档。
- **v3.1 Phase B** 使用 `4fa1fcd` 的 [原始流水线](https://github.com/wangxiangruirui/streaming-tasu/blob/4fa1fcd14187a94649494afdc8bdb823a1e83b2b/phase-b/run_phase_b_pipeline.sh)。在相应版本的已准备工作区中执行 `TASU_V31_NPUS=8 bash phase-b/run_phase_b_pipeline.sh` 会训练 2 轮、5,858 步、执行整句评测和常规在线回放。已有 `phase-b/run_blank_lora_e2` 时直接保留原目录。两种在线配置使用相同的 `best/`、`eval_best/phase_b_dev_sweep.json` 和 `online/data/librispeech-test-word-alignment.jsonl`。历史脚本直接引用外部 `$REPRO/bench-tools/score.py`。常规在线八卡结果仅存档了 test-clean。
- **v3.1 加速回放** 使用 `6e41b35` 的 [在线入口](https://github.com/wangxiangruirui/streaming-tasu/blob/6e41b35f6302736e580d15ac3d685189f6748e39/online/run_full_online_eval.py)，六卡，4 束，参数如下。回放使用独立输出目录。
- **v4 的历史 test** 使用 `33d5603` 训练的 D0 第 5,860 步。原始推理由 `runs/v4-step6-4n-20261216-1757/wait-bias-05-test/` 下封存的脚本实现。以 `frozen.json` 和 `checksums` 为准。当前回放入口已实现同一非排空块偏置，参数为 `4 fused-ge 1`、`--warmup-utterances 1 --wait-bias 0.5`。test-clean 使用 `full-test-clean/data/official_manifest.jsonl`，test-other 使用 `$REPRO/data/test-other-full/multitask.jsonl`。

在当前分支复核离线存档时执行以下命令。

```bash
for split in test-clean test-other; do
  source_dir="$REPRO/runs/table4-metrics/half_audio_finetuned-$split"
  python repro/score.py wer --manifest "$source_dir/official_manifest.jsonl" \
    --pred "$source_dir/hyp_pred" --upstream full-test-clean/runtime/Multitask \
    --wer-char 1 --out-dir "runs/review-offline-$split"
done
```

在 `6e41b35` 已准备好的环境中复核加速回放时执行以下命令。

```bash
python online/run_full_online_eval.py --run-dir phase-b/run_blank_lora_e2 \
  --out-dir runs/review-phase-b-fast --num-npus 6 --pace --max-sample-diff 16 \
  --annotations online/data/librispeech-test-word-alignment.jsonl \
  --chunk 11 --right 1 --qwen-beams 4 --llm-engine fused-ge --llm-attn sdpa \
  --generation-guards --agree-fast-path --scoring-mode shared-prefix
```

## 7. 回归检查

```bash
python -m unittest discover -s repro -p 'test_*.py'
(cd online && python -m unittest test_v4_session test_v4_replay test_eval_v4)
(cd phase-b && python -m unittest test_v4_data test_v4_train test_v4_model)
```

第一条只需要标准库。后两条需要 PyTorch 及项目依赖。CPU 测试覆盖数值边界、词元屏蔽、排空块、重打分、清单校验及续训。昇腾图模式和真实延迟需在目标硬件上另行测量。
