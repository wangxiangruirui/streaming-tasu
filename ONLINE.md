# TASU 与非蒸馏 SenseVoice v3.1

工作区位于昇腾 `/aistor/sjtu/hpc_stor01/home/wangxiangrui/ps-slm/Stream_v3.1`。原 `Stream` 保留为 v3 复现、评分与共享代码来源。

## 权重与对照

声学前端来自 hpc 的 `/hpc_stor03/sjtu_home/xiangrui.wang/sensevoice-stream/experiments/chunk-attention-v3/results/v3.1_left_history/best_streaming_ctc.pt`。这是开发集选中的非蒸馏 e32。SHA-256 为 `fc4a2a75fe0f12a28d2c34cdb5b4aa1b15dd3d04cecdc73804d48ed52f69c351`。昇腾保存于 `full-test-clean/assets/best_streaming_ctc.pt`。左历史为 `max(3 × 块长帧数, 30)`。正式口径沿用 660 毫秒、右看 1 帧。

Phase A 冻结模型权重，复跑既有开发集解码配置和声学重评分选参，随后评估 `test-clean`、`test-other`。Phase B 从作者公开投影层起步，冻结 v3.1，沿用两轮完整、截断、纯空白监督与投影层加 Qwen 低秩适配（LoRA）训练。分数均使用原官方清单及评分入口。

## 逐块输出接口

`online/streaming_tasu.py` 提供 `StreamingSession.accept(pcm, is_final=False, endpoint_sample=None)`，每次输入该会话的新音频。不定长音频包进入同一个特征和模型状态。每提交一个声学块，产出带修订号的 `partial` 快照。`stable_text` 是前 3 条候选在连续两块确认的完整词前缀，`unstable_text` 是可改尾部。如后续证据推翻稳定词，事件用 `stable_revoked_words` 报告，客户端按修订号替换。连接时序分类（CTC）的前缀搜索跨块继承空白和非空白状态，并保留原始逐帧对数概率供句末重评分。可选 `--kenlm` 只影响临时字幕，启用时需要可用的语言模型文件和 Python `kenlm`。

句末排空特征和模型后，在整句后验上运行原有的空白压缩与投影。按 Phase B 评测口径生成 Qwen 和 CTC 候选，用原有的 Qwen 条件分数与精确 CTC 序列分数选出 `final`。最终字幕可替换当前分段的整段临时字幕。音频结束后的重复空结束通知可忽略。

### 结束模式

| 选项 | 行为 |
| --- | --- |
| `--endpoint audio-eos` | 音频结束触发最后一段定稿。带明确采样点的外部判停可触发中间分段。 |
| `--endpoint probe` | 高置信空白越过门槛后记录 `eos_probe`。默认每段连续空白探测一次。用 `--probe-stride-frames` 可降低重复探测的频率。 |

外部语音活动检测（Voice Activity Detection，VAD）给出绝对 16 kHz 采样点，作为下一段开始的位置。当前音频包会按采样点切开。若通知晚到，按已保留的 PCM 重算切点两侧，对两段分别排空和重启特征、编码器及前缀搜索。文件清单可用 `endpoint_samples` 指定一组递增的内部切点。

原 B 阶段的截断前缀也带 EOS 标签。`bash phase-b/run_phase_b_pipeline.sh --wait-eos` 启动独立变体，给截断和纯空白标 `<|wait|>`，完整句保留 EOS，并对 50% 的完整句额外补 3–8 帧尾部高置信空白（避免模型将“尾部有无空白”当作 `<|wait|>` 捷径）。训练首步校验独立输出行梯度与更新；重评分在计算带 `<|wait|>` 模型的候选终止分时对 EOS 与 `<|wait|>` 取 `logaddexp`。训练后用 `probe` 对真句末和句内停顿记录两种概率（仅在 `eos >= threshold` 且 `eos > wait` 时记为候选切点）。`--minimum-blank-frames` 和 `--eos-threshold` 只控制诊断。

句末全程高置信空白直接返回空串。`--generation-guards` 启用动态预算与复读守卫（兼容 EOS 与 `<|wait|>`），`--agree-fast-path` 测试两边首选规范化一致时直接定稿。`--qwen-beams 2` 与 `--qwen-beams 1` 可单独和 4 束比较。`--scoring-mode audit-compact` 或 `audit-shared-prefix` 在保留原打分的情况下记录两种实现的得分偏差、赢家一致性及耗时。

### 回放与验收

在兼容昇腾镜像中进入本目录后，以下命令独立复核声学计算。输出文件应使用新路径。

```bash
python online/streaming_tasu.py \
  --manifest ../../tasu-reproduction/data/smoke/multitask.jsonl \
  --output online/ctc-smoke.jsonl --ctc-only --check-reference
```

要复核最终文字，传入本次训练的 `--ckpt-dir` 和 `--rescore-config`。用 `--pace` 按实际音频时间喂入，用 `--num-shards` 和 `--shard-id` 分片跑全量。`online/eval_online_metrics.py --events TRACE.jsonl --annotations WORDS.jsonl` 汇总首条非空字幕、每块可见时间、擦除、句末定稿（含 `vad_silence` 与 `max_segment_duration`）和误切探针等指标。词级对齐缺失时，相关指标标空。`online/run_dev_compare.sh` 支持 `beam4,beam2,beam1,guards,agreement,audit-compact,audit-shared-prefix` 对照并自动汇总 `.audit.json` 与官方词错误率。

实时二进制输入可从管道读入，例如 `python online/streaming_tasu.py --stdin-pcm float32le --input-rate 48000 --input-channels 2 --live-vad --max-live-segment-s 30 --ctc-only --output -`。`online/live_endpoint.py` 为持续流提供能量静音切段（`--live-vad`、`--vad-threshold-dbfs`、`--vad-silence-ms`）与单段最大时长上限（`--max-live-segment-s`，默认 30 秒，防止后验缓存无限增长）；`online/pcm_stream.py` 的 `accept_pcm` 也可接入已有 WebSocket 处理器。传输层先调用适配器重采样到 16 kHz，再将 PCM 和外部边界交给会话。

`shared-prefix` 缓存的生命周期是同一次句末重评分。跨块增量预填充应等声学压缩的同标签段闭合后再追加相应投影行，并在定稿时追加用户消息结尾和 assistant 提示。尾部空白是否保留取决于它随后是否变成句内短空白，因此它跟随未闭合段一起暂存。启用前需对照整句压缩行、Qwen 首词分数、候选排序及实时负载。

前端顶层解冻属于独立实验。先取得冻结前端的两个开发集和两个测试集结果，用相同的样本和文字归一化比较词错误率。旧离线存档的 `test-other` 6.9138% 来自过滤四个异常样本的口径，保留全量数以及共同过滤后的数值便于定位差异。

`online/test_ctc_stream.py` 可在中央处理器对照旧 Phase A 的一次性搜索，检查块边界的一致性。

原配方全量 Phase B 可在同一个八卡作业中先运行 `TASU_V31_SMOKE_NPUS=8 bash phase-b/run_train_smoke.sh`。单步检查及检查点回读通过后，`bash run_ab.sh b 8` 用每卡 4 条、累积 3 步训练两个遍历轮次，有效批量仍是 96。

### Phase B 后的全量逐块识别评测

原配方的 Phase B 先完成 `eval_best/` 的四切分整句评测，在两个开发集锁定重排参数，再在同一作业内运行 `online/run_full_online_eval.py`。在线阶段用最佳检查点以 660 ms、右看 1 帧按实际音频时钟回放 `test-clean` 2,620 条和 `test-other` 2,939 条。结果存入训练目录的 `online_eval/`。四路词错误率使用同一官方文本清洗和 WeNet 评分，分别为贪心 CTC、句末重排前最后一版逐块字幕、Qwen 首次转写和最终修订。

`online/data/librispeech-test-word-alignment.jsonl` 是 hpc 既有词级对齐清单，SHA-256 为 `ff6d2c3ba75909e4143562cc3d71bb290b3177af0334fb44edbbc1b9dbaf57f5`。用 `--ctc-timing-trace` 保存逐块贪心词元 ID。末子词延迟沿用 v3 口径，从匹配参考词的对齐词尾计到最后一个子词发出，分别汇报音频时钟和实际回放耗时的 P50、P90 与匹配覆盖。句末定稿延迟单列。
