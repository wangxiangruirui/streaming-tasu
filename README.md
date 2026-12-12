# Streaming TASU

流式语音识别，逐块输出可修订的 CTC 字幕，句末用 TASU 生成候选并联合重排。默认实验采用 660 ms 分块和一帧右看。详见 [在线识别说明](ONLINE.md)。

## 代码与实验

- [phase-a](phase-a/) 冻结模型，生成候选，在开发集选择重排参数。[评测摘要](phase-a/SUMMARY.md)
- [phase-b](phase-b/) 训练投影层与 Qwen LoRA，评测最优检查点。
- [online](online/) 流式状态、字幕、句末定稿与末子词延迟评测。
- [full-test-clean](full-test-clean/) 前端推理代码、训练配置与驱动。

初始快照来自昇腾 Stream_v3.1，前端为非蒸馏 v3.1。依赖上游 [ps-slm](https://github.com/PigeonDan1/ps-slm/tree/00757c8c1a3a3a3c0dca62d9658e60a36bcc3341) 及集群已有的共享运行环境。仅保存本项目新版工作区的源码、配置和说明。

## 在昇腾恢复环境

在 ps-slm 旁或其下独立克隆本仓库。运行以下命令连接原有共享依赖，脚本不会覆盖已有文件。

```bash
bash link_dependencies.sh /aistor/sjtu/hpc_stor01/home/wangxiangrui/ps-slm/Stream
```

另需从原 Stream_v3.1 工作区挂载 full-test-clean/assets/best_streaming_ctc.pt 和 online/data/librispeech-test-word-alignment.jsonl，保留集群上的 SenseVoice、Qwen、作者投影权重及 LibriSpeech 路径。online/run_smoke.sh 还默认使用同级 Stream 下的旧适配器。环境就绪后在计算节点执行 `bash run_ab.sh smoke 1`。

## Git 工作流

main 保存已验证的基线。每次实验用 `git switch -c exp/实验名` 创建分支，提交代码和配置。实验记录写明 git rev-parse HEAD、权重校验值、数据集、作业号和结果路径。合并验证过的改动后用 Git 标签标记里程碑。运行中的作业使用独立检出目录，避免切换分支改变正在读取的脚本。

默认只跟踪 Python、Shell、Markdown 和指定配置。新增其他格式时请更新 .gitignore。权重、音频、训练状态与逐句输出留在集群。
