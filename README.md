# vidagent — 本地多 Agent 视频生成 Harness

**中文 · [English](#english)**

给一个创意，自动完成 剧本 → 分镜 → 提示词 → 角色立绘 → 关键帧 → 视频 → 质检重试 → 剪辑成片。
模型全部是**可替换的后端插件**：现在接开源模型（LTX-2.x / Wan2.2 / Qwen）或云端 API（智谱、Claude、fal.ai），以后接你自己训练的模型，上层不用改。

设计参考了 [ViMax](https://github.com/HKUDS/ViMax)（角色/场景抽取、角色立绘做一致性锚点、
多候选关键帧 + VLM 择优、`class_path + init_args` 配置后端），并加上了本地部署需要的工程能力。

## 长视频问答 Agent（Video-MME）

在同一个 harness 上搭建的长视频理解 Agent：用 LangGraph 编排镜头切分、抽帧、SigLIP 检索关键片段、VLM（本地 Qwen3-VL-8B）定位证据，最后回答并附上证据时间戳。
在 Video-MME long 子集上，与不看画面的 blind、同帧数均匀采样做配对比较，在开发集上做逐题 Bad Case 归因，再在没看过的留出集上验证改进。

**留出集结果**（10 个长视频，30 题，30–60 分钟/视频）：

| 方法 | 准确率 | 95% CI | 说明 |
|---|---|---|---|
| blind | 36.7% | 20.0–53.3 | 只看题目，不看画面 |
| uniform-32 | 46.7% | 30.0–63.3 | 均匀抽 32 帧（同帧数对照） |
| Agent v1 | 50.0% | 33.3–66.7 | 检索 + 证据定位，可提前停止 |
| Agent v2 | 53.3% | 36.7–70.0 | 按 Bad Case 改进：用满帧预算，帧优先于笔记 |
| uniform-32 + 字幕 | 53.3% | 36.7–70.0 | |
| **Agent v2 + 字幕** | **56.7%** | 36.7–73.3 | |

Agent v2 比 uniform-32 高 6.7 个点，但 n=30 时配对检验不显著（p = 0.73）。开发集上 v1 反而低于 uniform-32。完整的置信区间、Bad Case 分析和负结果都在文档里。

- 技术文档：[docs/LONG_VIDEO_QA.md](https://github.com/Henryhuangsice/vidagent/blob/feat/long-video-qa/docs/LONG_VIDEO_QA.md)（中英双语）
- 逐题结果：[docs/results](https://github.com/Henryhuangsice/vidagent/blob/feat/long-video-qa/docs/results)
- 代码在 `feat/long-video-qa` 分支，见 [PR #2](https://github.com/Henryhuangsice/vidagent/pull/2)

## 演示：《橘色涟漪》

用智谱免费模型端到端实跑（2026-12-03）：4 个镜头，20 秒，费用 0；质检自动打分，1 个镜头被要求重拍。

![橘色涟漪](docs/media/orange-ripples-preview.gif)

[观看完整成片（MP4）](docs/media/orange-ripples.mp4) · [技术报告：用了什么、怎么做、实测数据、后续计划](docs/TECHNICAL_REPORT.md)

![审片界面](docs/media/review-ui.jpg)

## 长视频问答 Agent（Video-MME）

在同一个 harness 上搭建的长视频理解 Agent：用 LangGraph 编排镜头切分、抽帧、SigLIP 检索关键片段、VLM 定位证据，最后回答并附上时间戳。
在 Video-MME long 子集上，与 blind、均匀采样（同帧数对照）配对比较，并做逐题 Bad Case 归因，再到留出集上验证改进。
留出集（30 题）结果：blind 36.7%，uniform-32 46.7%，agent v2 53.3%，agent v2 + 字幕 56.7%；差异方向一致，但 n=30 下统计上不显著，文档里有完整的置信区间和负结果分析。
详见 [长视频问答技术文档 / Long-Video QA](docs/LONG_VIDEO_QA.md)（中英双语）。

```bash
uv sync --extra longvideo
vidagent lvqa run -c configs/lvqa_mlx.yaml -m blind uniform-32 agent   # 本地 Qwen3-VL-8B，无需 API Key
```

## 文档

- [技术报告 / Technical Report](docs/TECHNICAL_REPORT.md)（中英双语）：技术栈、设计、真实模型实跑结果、后续计划
- [技术文档](docs/技术文档.md)：架构、模块、数据模型、流水线、后端接口、API
- [使用文档](docs/使用文档.md)：安装、界面操作、命令行、本地/云端配置、常见问题
- [工作计划](docs/工作计划.md)：当前状态、下一阶段任务与完成标准

## 快速开始（无需任何模型）

```bash
uv sync
uv run pytest -q
uv run vidagent run "一个女孩在雨后的街道找回走失的橘猫" -c configs/mock.yaml
uv run vidagent status runs/<项目id>
```

Mock 后端会用 ffmpeg 生成真实的图片/视频文件，整条流水线（含一次 质检→重试）几秒跑完。

## Web 界面

```bash
PYTHONPATH=src uv run python -m vidagent.cli ui      # 打开 http://127.0.0.1:7860
```

- **演示模式**（`configs/demo.yaml`）：Mock 后端 + 模拟耗时，约 20 秒看完整条流水线；**本地模型** 走 `configs/local.yaml`
- 实时进度条（8 个阶段）、分镜墙（悬停播放、评分环、重拍次数、出镜角色）、成片播放与下载
- 点开镜头：改景别/运镜/动作/台词/提示词 → 保存后**只重做这个镜头**；或「换种子重抽」
- 「分镜后暂停」：先审分镜再继续；角色页可改外观（只重做含该角色的镜头）；日志页看每次调用耗时与内存调度

## 流水线

```
idea ─► Screenwriter ─► StoryboardArtist ─► PromptEngineer          (LLM 阶段)
          风格/角色/场景      镜头列表            首帧/视频/负向提示词
     ─► 角色立绘 ─► 关键帧×N ─► KeyframeSelector                    (图像 + VLM)
     ─► Animator ─► VideoCritic ─┬─ 通过 ─► Editor(ffmpeg) ─► final.mp4
                    ▲            │
                    └─ 改写提示词重试 ┘（max_video_retries 次）
```

| 设计点 | 实现 |
|---|---|
| 外层确定、局部智能 | 固定 DAG（`pipelines/idea2video.py`），Agent 只做创作/判断 |
| 结构化通信 | Pydantic schema；JSON 解析失败把错误回喂给模型重试 |
| 增量 & 断点续跑 | 每个镜头/角色记录输入哈希，只重做变化的部分；`project.json` 每步落盘 |
| 人工介入 | `--until storyboard` 暂停 → 手改 `project.json` → `vidagent resume` |
| 内存调度 | 每个后端声明 `mem_gb`，超预算按 LRU 卸载；按模型类型分批执行减少切换 |
| 缓存 | 模型调用按（模型指纹 + 消息 + 图片内容）哈希缓存在 `runs/.cache` |
| 可观测 | `runs/<id>/trace.jsonl` 记录每次阶段/调用的耗时、成败、重试 |

## 接入真实模型（`configs/local.yaml`）

1. **LLM + VLM**：装 LM Studio，下载 `Qwen3.6-35B-A3B`（MLX 4bit）和一个 Qwen-VL，开启本地服务(:1234)；
   把 yaml 里的 `model` 改成 `lms ls` 显示的名字。（或用 Ollama：`base_url: http://localhost:11434/v1`, `provider: ollama`）
2. **图像/视频**：装 ComfyUI，按 `workflows/README.md` 导出两个 API 模板。
   或者用 `CommandVideo` 直接包一个 MLX 版 LTX-2.x 命令行（见 `backends/command.py`）。
3. 运行：`uv run vidagent run "你的创意" -c configs/local.yaml --until storyboard`，先看分镜再继续。

## 云端 API（`configs/zhipu.yaml` / `configs/cloud.yaml` / `configs/hybrid.yaml`）

本地方案保留不变，云端是并列的另一组后端，界面上直接切换：

| 配置 | 文本 / 质检 | 图像 / 视频 | 需要的密钥 |
|---|---|---|---|
| `demo` | Mock | Mock | — |
| `local` | 本地 LM Studio（Qwen） | 本地 ComfyUI | — |
| `hybrid` | 本地 LM Studio（Qwen） | fal.ai（FLUX / LTX-2） | `FAL_KEY` |
| `cloud` | Claude（`claude-opus-5-5`） | fal.ai（FLUX / LTX-2） | `ANTHROPIC_API_KEY`（或 `ant auth login`）+ `FAL_KEY` |
| `zhipu` | 智谱 GLM-4.7-Flash / GLM-4.6V-Flash（免费） | 智谱 CogView-3-Flash / CogVideoX-Flash（免费） | `ZHIPU_API_KEY` |

1. `cp .env.example .env`，填入密钥（`.env` 不会被提交；界面会实时检测，缺密钥时禁止开跑）。
2. 首次付费运行前，到 `https://fal.ai/models/<模型id>` 核对参数名，改 YAML 里的 `arguments` / `output`。
   换 Kling / Veo / Seedance 也只是改这三项。
3. 其它 OpenAI 兼容的大模型（DeepSeek、通义千问、OpenRouter…）用 `OpenAICompatChat` + `api_key_env` 接入，示例见 `cloud.yaml` 顶部注释。

后端实现：
- `backends/anthropic_chat.py`：官方 SDK；结构化 JSON 输出、图片输入、`effort` 控制思考深度，默认开启服务端拒答回退（`fallbacks: "default"`）。
- `backends/fal.py`：fal 队列 API（提交 → 轮询 → 取结果 → 下载）；本地图片以 data URI 内联上传；
  云端视频常只支持 6/8/10 秒，`duration_choices` 取能覆盖镜头的最短档，剪辑时再裁回分镜时长。
- `backends/zhipu.py`：智谱生图（同步）与图生视频（提交 → 轮询 `async-result` → 下载）；按模型支持的尺寸取最接近的宽高比。
  文本 / 视觉模型走 `OpenAICompatChat`，配置了 `fallback_models`：主模型持续限流时自动换用其他免费模型。
  免费档会突发限流，所有请求对 429 / 5xx 指数退避重试。实测数据见 [技术报告](docs/TECHNICAL_REPORT.md)。

> 换模型 = 改 YAML。新增一种后端 = 继承 `backends/base.py` 里的 `ChatBackend / ImageBackend / VideoBackend`。

## 目录

```
src/vidagent/
  schemas.py            所有结构化数据
  core/                 config / context / cache / scheduler / tracing / store / util
  backends/             base, mock, openai_compat, comfyui, command, anthropic_chat, fal, zhipu
  agents/               writers(编剧/分镜/提示词)  reviewers(选帧/质检)  editor(剪辑)
  pipelines/idea2video  主流水线
  cli.py                vidagent run / resume / status / ui
  server.py             Web API（任务队列、单镜头编辑、文件服务）
  web/                  前端单页（index.html / app.css / app.js，无需构建）
configs/                mock（测试） demo（演示） local（本地） hybrid（本地+云） cloud（全云端） zhipu（智谱免费模型）
docs/media/             演示成片、预览动图、界面截图
workflows/              ComfyUI API 模板（自行导出）
tests/                  端到端 mock 测试 + 单元测试
```

## 已知事项

- macOS 上 uv 生成的 editable `.pth` 会被打上 hidden 标志（每次重装都会），Python 3.12+ 会跳过它，
  导致 `No module named vidagent`。最稳的办法是命令前加 `PYTHONPATH=src`（测试已在 pyproject 里配好）；
  或临时执行 `chflags nohidden .venv/lib/python3.12/site-packages/*.pth`
- LM Studio 同时托管 LLM 和 VLM 时，卸载依赖 `lms` 命令行；也可在 LM Studio 设置里开启 JIT 自动卸载。

## 路线图

- [x] 阶段 1：数据结构 / 编排 / 缓存 / 调度 / 追踪 / Mock 全流程
- [x] 阶段 1.6：云端 API 后端（Claude + fal.ai）、混合模式、`.env` 密钥管理
- [x] 阶段 2a：云端首跑——智谱免费模型端到端出片（4 镜 20 秒，见上方演示）
- [ ] 阶段 2b：接入 ComfyUI + LTX-2.x，实测单镜头耗时；fal.ai 首跑核对参数与成本
- [ ] 阶段 3：TTS 配音（视频后端不出声时）、保留质检最高分版本、镜头间首尾帧衔接
- [x] 阶段 1.5：Web 审片界面（FastAPI + 原生前端）：进度、分镜墙、单镜头编辑重做、角色编辑、日志
- [ ] 阶段 4：评估集（固定 20–50 个创意自动打分回归）
- [ ] 阶段 5：MCP 服务端，暴露流水线给 Claude Code 等 Agent 调用；接入自训模型

---

## English

**vidagent** is a multi-agent video generation harness. From a one-line idea it writes a script,
plans shots, writes prompts, draws character portraits and keyframes, animates each shot, reviews
the result with a vision model (reshooting failures), and edits the final film with ffmpeg.
Every model is a pluggable backend declared in YAML: offline mocks, local models (LM Studio / Ollama
+ ComfyUI), or cloud APIs (Zhipu, Claude, fal.ai).

**Long-video QA agent (Video-MME).** The same harness runs a LangGraph long-video QA agent:
shot segmentation, SigLIP frame retrieval, VLM evidence grounding (local Qwen3-VL-8B), and answers
with timestamps. On held-out Video-MME long videos (30 questions) it scores 53.3% (v2) and 56.7%
(v2 + subtitles), against 46.7% for equal-budget uniform sampling and 36.7% blind. The direction is
consistent, but the differences are not significant at n = 30. See
[docs/LONG_VIDEO_QA.md](https://github.com/Henryhuangsice/vidagent/blob/feat/long-video-qa/docs/LONG_VIDEO_QA.md#english) and [PR #2](https://github.com/Henryhuangsice/vidagent/pull/2).

**Demo**: *Orange Ripples* (above) was made end to end with Zhipu's free models on 2026-12-03:
4 shots, 20 seconds, zero cost; the critic scored each shot and sent one back for a reshoot.
See the [Technical Report](docs/TECHNICAL_REPORT.md#english) for the stack, design, measured
timings, known issues and roadmap.

```bash
uv sync
uv run pytest -q                                         # offline tests
uv run vidagent run "a girl finds her lost cat after the rain" -c configs/mock.yaml   # no models needed
PYTHONPATH=src uv run python -m vidagent.cli ui          # review UI at http://127.0.0.1:7860
```

To use real models, copy `.env.example` to `.env`, add the key for the config you pick
(`ZHIPU_API_KEY` for `configs/zhipu.yaml`), and run with `-c configs/<name>.yaml`.

**Long-video QA.** The same harness also runs a LangGraph long-video QA agent: shot segmentation,
SigLIP frame retrieval, VLM evidence grounding, and answers with timestamps. It is benchmarked on
Video-MME (long) against blind and equal-budget uniform baselines, with paired statistics, a
bad-case analysis and a held-out check (30 questions: blind 36.7%, uniform-32 46.7%, agent v2 53.3%,
agent v2 + subtitles 56.7%; consistent direction, not significant at n = 30). See [Long-Video QA](docs/LONG_VIDEO_QA.md#english).

The design draws on [ViMax](https://github.com/HKUDS/ViMax); vidagent adds incremental redo and
resumable runs, caching, memory scheduling, tracing, a review UI and the real-model hardening
described in the report.
