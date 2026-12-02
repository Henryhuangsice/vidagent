# vidagent 技术报告 · Technical Report

**[中文](#中文) · [English](#english)**

> 更新于 2026-12-03 · Updated 2026-12-03

![橘色涟漪：真实模型生成的 4 镜短片 / Orange Ripples: a 4-shot film made with real models](media/orange-ripples-preview.gif)

[观看完整成片 / Watch the full film（MP4，20 s）](media/orange-ripples.mp4)

---

## 中文

### 1. 这是什么

vidagent 是一个**多 Agent 视频生成 Harness**。输入一句创意，它自动完成
剧本 → 分镜 → 提示词 → 角色立绘 → 关键帧 → 视频 → 质检重拍 → 剪辑成片。

它本身不训练、也不包含视频大模型。所有模型（文本、视觉、图像、视频）都是可替换的后端，
在 YAML 里声明，换模型不改流程代码。目前支持离线模拟、本地模型（LM Studio / Ollama + ComfyUI）、
云端 API（Claude、fal.ai、智谱），以及本地写作 + 云端出片的混合模式。

2026-12-03 用智谱的免费模型第一次端到端实跑，生成了上面这支 4 镜、20 秒的短片《橘色涟漪》。

### 2. 用了什么

| 层 | 技术 | 用途 |
|---|---|---|
| 语言与工程 | Python 3.12、uv、pytest | 主体代码、依赖管理、21 个离线测试 |
| 数据模型 | Pydantic v2 | Agent 之间的结构化输入输出与校验 |
| 编排 | 自研 8 阶段 DAG | 固定流程、增量哈希、断点续跑 |
| 服务与界面 | FastAPI、原生 HTML/CSS/JS | 任务 API、审片界面（无构建步骤） |
| 媒体处理 | ffmpeg / ffprobe | 抽帧质检、片段归一化、裁剪与拼接 |
| HTTP | httpx | 调用各模型 API，测试中用 `MockTransport` 模拟 |
| 文本 / 视觉模型 | 智谱 GLM-4.7-Flash、GLM-4.6V-Flash；Claude；任意 OpenAI 兼容接口 | 编剧、分镜、写提示词、选关键帧、视频质检 |
| 图像 / 视频模型 | 智谱 CogView-3-Flash、CogVideoX-Flash；fal.ai（FLUX、LTX-2）；ComfyUI | 立绘、关键帧、图生视频 |

### 3. 怎么做的

#### 3.1 流水线

```
创意 ─► 编剧 ─► 分镜师 ─► 提示词工程师                      （文本模型）
         风格/角色/场景   镜头列表   首帧/视频/负向提示词
     ─► 角色立绘 ─► 每镜 N 张候选关键帧 ─► 选帧 Agent        （图像 + 视觉模型）
     ─► 图生视频 ─► 质检 Agent ─┬─ 通过 ─► ffmpeg 剪辑 ─► final.mp4
                    ▲           │
                    └─ 改写提示词重拍 ┘（最多 max_video_retries 次）
```

#### 3.2 关键设计

| 设计 | 做法 | 解决的问题 |
|---|---|---|
| 外层确定、局部智能 | 流程固定为 DAG，Agent 只负责创作和打分，不决定下一步做什么 | 行为可预测，失败可定位 |
| 结构化通信 | Agent 之间只传 Pydantic 对象；输出不合法就把错误回传给模型重答 | 模型输出可校验、可落盘 |
| 增量与续跑 | 每个镜头、角色记录输入哈希，只重做变化的部分；`project.json` 每步原子写盘 | 改一个镜头只重做这一个；中断后接着跑 |
| 角色一致性 | 先生成角色立绘，作为每张关键帧的参考；角色外观描述逐字写进每条提示词 | 跨镜头人物不走样 |
| 多候选择优 | 每镜生成多张关键帧，由视觉模型挑最好的一张 | 降低单次生成的随机性 |
| 质检闭环 | 视觉模型对视频抽帧打分；不及格就用它改写的提示词重拍 | 自动发现并修正明显错误 |
| 内存调度 | 每个后端声明占用内存，超预算时按 LRU 卸载 | 本地大模型在一台 Mac 上轮流运行 |
| 可观测 | 每次阶段、模型调用、调度事件写入 `trace.jsonl` | 能精确统计耗时、失败和重试 |
| 人工介入 | 可在分镜后暂停；界面里可改单个镜头或角色，只重做受影响的部分 | 人机协作，而不是一次性黑盒 |

#### 3.3 接入真实模型时解决的问题

第一次接入真实模型时，暴露出模拟测试发现不了的问题。为此新增了智谱后端
（`backends/zhipu.py`、`configs/zhipu.yaml`），并修复了下面几处：

| 现象 | 原因 | 处理 |
|---|---|---|
| 第一次调用就返回 429 | 免费档会突发限流 | 对 429 和 5xx 指数退避重试，并遵守 `Retry-After`（`core/util.py: send_with_retry`） |
| 视觉模型持续返回 “访问量过大” | `glm-4.6v-flash` 在平台侧过载，重试也无效 | 支持 `fallback_models`：主模型持续限流时，依次换用同平台其他免费模型（`glm-4.1v-thinking-flash`、`glm-4v-flash`） |
| 模型把 JSON Schema 原样抄回来 | 小模型把完整 Schema 当成答案 | 改为给“填空式”模板，如 `{"best_index": "<integer >= 0>"}`，附字段说明；检测到抄回 Schema 时明确要求重答（`json_skeleton`、`looks_like_schema`） |
| 关闭“思考”后 JSON 结构错乱 | `glm-4.7-flash` 关闭思考时会额外包一层 | 保留思考模式，以速度换正确率 |
| 视频接口没有时长参数 | `cogvideox-flash` 固定输出约 5 秒 | 分镜默认 5 秒；剪辑时把更长的片段裁回计划时长 |
| 视频提示词被截断 | 接口限制 512 字符 | 后端截断，并在配置里说明 |

### 4. 实测结果（2026-12-03）

创意：「一个女孩在雨后的街道找回走失的橘猫」 · 配置：`configs/zhipu.yaml` · 费用：0

![成片逐帧 / Film frames](media/orange-ripples-frames.jpg)

| 指标 | 结果 |
|---|---|
| 成片 | 4 个镜头，20.0 秒，1280×720 |
| 质检评分（满分 10，及格 7） | 8 / 5 / 7 / 8；3 个镜头一次通过 |
| 重拍 | 1 次（第 2 镜，“镜头没有保持静止、猫的位置与分镜不符”） |
| 单段视频生成 | 49–69 秒，平均约 56 秒 |
| 单张图像生成 | 8–13 秒 |
| 单次质检调用 | 24–38 秒 |

各阶段耗时（无故障时的单次运行，单位：秒）：

| 剧本 | 分镜 | 提示词 | 立绘 | 关键帧 | 生成视频 | 质检 | 剪辑 | 合计 |
|---|---|---|---|---|---|---|---|---|
| 44 | 47 | 371 | 17 | 135 | 231 | 192 | 2 | 约 1039（17 分钟） |

观察：

- **最慢的是写提示词。** 免费文本模型先“思考”再回答，单次 30–100 秒；4 个镜头用了 6 次调用，其中 2 次是格式不合格后的重答。
- **角色一致性较好。** 黄雨衣、红伞、橘猫的红项圈在各镜头之间保持一致。
- **质检有效，但重拍不一定更好。** 第 2 镜第一次 6 分，重拍后 5 分；当前实现保留最后一版，应改为保留最高分版本。
- **画面缺陷**：最后一镜人脸有轻微变形；所有画面带平台添加的 “AI生成” 水印；CogVideoX-Flash 不出声，成片无音轨内容。

审片界面：

![审片界面 / Review UI](media/review-ui.jpg)

### 5. 有什么作用

- **对创作者**：一句话得到带分镜的成片初稿；可以只改一个镜头、换一次随机种子，而不必整片重来。
- **对模型选型**：同一套流程下切换模型只改 YAML，`trace.jsonl` 记录每一步的耗时和失败，便于对比不同模型的速度、稳定性和效果。
- **对自训模型**：实现一个 `VideoBackend` 即可接入，直接复用编剧、分镜、质检和剪辑。
- **对 Agent 工程**：示范了在不稳定的免费模型上如何做结构化输出、限流兜底、自动质检和断点续跑。

### 6. 已知问题

- 中途失败后续跑时，已生成的候选关键帧会被重新生成（本次 8 张需求实际生成 24 张）。
- 质检用尽重试后保留最后一版，而不是最高分的一版。
- 只做了一次实跑，数据不足以代表稳定水平。
- 本地（LM Studio + ComfyUI）和 fal.ai 路径仍未实跑；Claude 结构化输出未经真实 API 验证。
- 没有配音和背景音乐；镜头之间没有首尾帧衔接。

### 7. 后续打算

| 优先级 | 计划 | 完成标准 |
|---|---|---|
| P0 | 修复续跑时重复生成关键帧 | 中断后续跑，不再重复调用图像模型 |
| P0 | 质检保留最高分版本 | 重拍用尽时采用历史最高分片段 |
| P1 | 评估集：固定 20–50 个创意自动跑 | 输出通过率、平均分、重拍率、耗时、费用，用于回归对比 |
| P1 | 模型对比 | 在评估集上对比智谱免费模型、GLM-5.3-Flash、Claude、fal（LTX-2 / Kling） |
| P1 | 配音与音乐 | TTS 合成台词 + 背景音乐 + 混音 |
| P2 | 镜头衔接与一致性 | 下一镜参考上一镜尾帧；接入支持参考图的视频模型 |
| P2 | 本地模型实跑 | LM Studio + ComfyUI 跑通，记录速度与内存峰值 |
| P3 | MCP 服务端 | 把流水线和镜头编辑暴露为工具，供 Claude Code 等 Agent 调用 |
| 远期 | 自训模型 | 在开源底座上做 LoRA 微调，作为后端接入并在评估集上对比 |

### 8. 致谢

流程设计参考了 [ViMax](https://github.com/HKUDS/ViMax)：角色与场景抽取、角色立绘作为一致性锚点、
多候选关键帧 + 视觉模型择优、配置化后端。vidagent 在此基础上增加了增量重做与断点续跑、
模型调用缓存、内存调度、调用追踪、Web 审片界面，以及本文第 3.3 节中的真实模型适配。

---

## English

### 1. What it is

vidagent is a **multi-agent video generation harness**. Given a one-line idea, it produces a finished film:
script → storyboard → prompts → character portraits → keyframes → video → review and reshoot → edit.

It does not train or ship a video model. Every model (text, vision, image, video) is a pluggable backend
declared in YAML, so switching models never touches pipeline code. It currently supports offline mocks,
local models (LM Studio / Ollama + ComfyUI), cloud APIs (Claude, fal.ai, Zhipu), and a hybrid of local
writing with cloud rendering.

On 2026-12-03 it ran end to end on real models for the first time, using Zhipu's free models, and produced
the 4-shot, 20-second film *Orange Ripples* shown above.

### 2. What it uses

| Layer | Technology | Purpose |
|---|---|---|
| Language and tooling | Python 3.12, uv, pytest | Core code, dependencies, 21 offline tests |
| Data model | Pydantic v2 | Structured, validated messages between agents |
| Orchestration | Custom 8-stage DAG | Fixed flow, incremental hashing, resumable runs |
| Service and UI | FastAPI, plain HTML/CSS/JS | Job API and review UI (no build step) |
| Media | ffmpeg / ffprobe | Frame sampling for review, clip normalisation, trimming, concatenation |
| HTTP | httpx | Model API calls; `MockTransport` in tests |
| Text / vision models | Zhipu GLM-4.7-Flash, GLM-4.6V-Flash; Claude; any OpenAI-compatible API | Screenwriting, storyboarding, prompt writing, keyframe selection, video review |
| Image / video models | Zhipu CogView-3-Flash, CogVideoX-Flash; fal.ai (FLUX, LTX-2); ComfyUI | Portraits, keyframes, image-to-video |

### 3. How it works

#### 3.1 Pipeline

```
idea ─► Screenwriter ─► Storyboard artist ─► Prompt engineer          (text model)
         style/characters/scenes   shot list   first-frame/video/negative prompts
     ─► Portraits ─► N keyframe candidates per shot ─► Keyframe selector   (image + vision)
     ─► Image-to-video ─► Video critic ─┬─ pass ─► ffmpeg edit ─► final.mp4
                            ▲           │
                            └─ rewrite prompt and reshoot ┘ (up to max_video_retries)
```

#### 3.2 Key design decisions

| Decision | Implementation | Problem it solves |
|---|---|---|
| Deterministic outside, smart inside | The flow is a fixed DAG; agents only create and judge, never choose the next step | Predictable behaviour, easy to locate failures |
| Structured messages | Agents exchange Pydantic objects only; invalid output is sent back to the model with the error | Model output can be validated and persisted |
| Incremental and resumable | Every shot and character stores an input hash, so only changed items are redone; `project.json` is written atomically after each step | Editing one shot redoes only that shot; interrupted runs continue |
| Character consistency | Portraits are generated first and used as references for every keyframe; appearance text is copied verbatim into every prompt | Characters stay recognisable across shots |
| Best-of-N keyframes | Several keyframes per shot; a vision model picks the best | Less randomness from a single sample |
| Review loop | A vision model scores sampled frames; failing shots are reshot with its rewritten prompt | Obvious errors are caught and fixed automatically |
| Memory scheduling | Each backend declares its memory; LRU unloading when over budget | Large local models take turns on one Mac |
| Observability | Every stage, model call and scheduler event goes to `trace.jsonl` | Exact timing, failure and retry statistics |
| Human in the loop | Pause after the storyboard; edit one shot or character in the UI and redo only what it affects | Collaboration instead of a one-shot black box |

#### 3.3 Problems solved when connecting real models

The first real run exposed problems that mocks cannot. A Zhipu backend was added
(`backends/zhipu.py`, `configs/zhipu.yaml`) and the following were fixed:

| Symptom | Cause | Fix |
|---|---|---|
| HTTP 429 on the very first call | Free tiers throttle in bursts | Exponential backoff on 429 and 5xx, honouring `Retry-After` (`core/util.py: send_with_retry`) |
| Vision model kept answering "too much traffic" | `glm-4.6v-flash` was overloaded on the provider side; retries did not help | `fallback_models`: when the main model stays rate-limited, try other free models on the same platform (`glm-4.1v-thinking-flash`, `glm-4v-flash`) |
| The model returned the JSON Schema itself | Small models mistook the full schema for the answer | Send a fill-in template such as `{"best_index": "<integer >= 0>"}` plus field notes; detect echoed schemas and ask again explicitly (`json_skeleton`, `looks_like_schema`) |
| JSON broke with "thinking" disabled | `glm-4.7-flash` wraps the output in an extra layer when thinking is off | Keep thinking on, trading speed for correctness |
| No duration parameter for video | `cogvideox-flash` always returns about 5 seconds | Shots default to 5 seconds; the editor trims longer clips to the planned length |
| Video prompts cut off | The API limits prompts to 512 characters | The backend truncates, and the config documents it |

### 4. Results (2026-12-03)

Idea: "A girl finds her lost orange cat on a street after the rain" · Config: `configs/zhipu.yaml` · Cost: 0

| Metric | Result |
|---|---|
| Film | 4 shots, 20.0 s, 1280×720 |
| Review scores (out of 10, pass at 7) | 8 / 5 / 7 / 8; three shots passed first time |
| Reshoots | 1 (shot 2: "camera does not stay static; the cat is not where the storyboard puts it") |
| Video generation per clip | 49–69 s, about 56 s on average |
| Image generation per image | 8–13 s |
| Review call | 24–38 s |

Stage timings for one run without failures, in seconds:

| Script | Storyboard | Prompts | Portraits | Keyframes | Video | Review | Edit | Total |
|---|---|---|---|---|---|---|---|---|
| 44 | 47 | 371 | 17 | 135 | 231 | 192 | 2 | about 1039 (17 min) |

Observations:

- **Prompt writing is the slowest stage.** The free text model thinks before answering, taking 30–100 s per call. Four shots took six calls, two of them retries after invalid output.
- **Characters stay consistent.** The yellow raincoat, the red umbrella and the cat's red collar match across shots.
- **Review works, but a reshoot is not always better.** Shot 2 scored 6 first and 5 after the reshoot; the harness keeps the last take, and should keep the best one instead.
- **Visual defects**: slight face distortion in the last shot; every frame carries the provider's "AI生成" (AI-generated) watermark; CogVideoX-Flash produces no sound, so the film's audio track is silent.

### 5. What it is for

- **For creators**: a storyboarded first cut from one sentence; change one shot or reroll one seed instead of starting over.
- **For model selection**: switching models is a YAML change, and `trace.jsonl` records the time and failures of every step, so models can be compared on speed, stability and quality under the same pipeline.
- **For custom models**: implement one `VideoBackend` and reuse screenwriting, storyboarding, review and editing as they are.
- **For agent engineering**: a working example of structured output, rate-limit fallbacks, automatic review and resumable runs on top of unreliable free models.

### 6. Known issues

- After a mid-run failure, resuming regenerates keyframe candidates that already exist (8 were needed this run; 24 were generated).
- When reshoots run out, the last take is kept rather than the highest-scoring one.
- Only one real run so far; the numbers do not yet represent stable performance.
- The local (LM Studio + ComfyUI) and fal.ai paths have not run on real models; Claude structured output has not been checked against the real API.
- No voice-over or music; no first/last-frame continuity between shots.

### 7. Next steps

| Priority | Plan | Done when |
|---|---|---|
| P0 | Stop regenerating keyframes on resume | Resuming after a failure makes no repeated image calls |
| P0 | Keep the best-scoring take | When reshoots run out, the highest-scoring clip is used |
| P1 | Evaluation set of 20–50 fixed ideas | Reports pass rate, mean score, reshoot rate, time and cost for regression checks |
| P1 | Model comparison | Zhipu free models vs GLM-5.3-Flash vs Claude vs fal (LTX-2 / Kling) on the evaluation set |
| P1 | Voice and music | TTS dialogue, background music and mixing |
| P2 | Shot continuity and consistency | Next shot references the previous shot's last frame; video models that accept reference images |
| P2 | Real local run | LM Studio + ComfyUI end to end, with speed and peak memory recorded |
| P3 | MCP server | Expose the pipeline and shot editing as tools for agents such as Claude Code |
| Long term | Custom models | LoRA fine-tuning on an open base model, plugged in as a backend and compared on the evaluation set |

### 8. Acknowledgements

The pipeline design draws on [ViMax](https://github.com/HKUDS/ViMax): character and scene extraction,
portraits as consistency anchors, best-of-N keyframes chosen by a vision model, and config-driven backends.
vidagent adds incremental redo and resumable runs, a model-call cache, memory scheduling, call tracing,
a web review UI, and the real-model adaptations in section 3.3.
