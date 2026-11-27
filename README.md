# vidagent — 本地多 Agent 视频生成 Harness

给一个创意，自动完成 剧本 → 分镜 → 提示词 → 角色立绘 → 关键帧 → 视频 → 质检重试 → 剪辑成片。
模型全部是**可替换的后端插件**：现在接开源模型（LTX-2.x / Wan2.2 / Qwen），以后接你自己训练的模型，上层不用改。

设计参考了 [ViMax](https://github.com/HKUDS/ViMax)（角色/场景抽取、角色立绘做一致性锚点、
多候选关键帧 + VLM 择优、`class_path + init_args` 配置后端），并加上了本地部署需要的工程能力。

## 文档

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

## 云端 API（`configs/cloud.yaml` / `configs/hybrid.yaml`）

本地方案保留不变，云端是并列的另一组后端，界面上直接切换：

| 配置 | 文本 / 质检 | 图像 / 视频 | 需要的密钥 |
|---|---|---|---|
| `demo` | Mock | Mock | — |
| `local` | 本地 LM Studio（Qwen） | 本地 ComfyUI | — |
| `hybrid` | 本地 LM Studio（Qwen） | fal.ai（FLUX / LTX-2） | `FAL_KEY` |
| `cloud` | Claude（`claude-opus-5-5`） | fal.ai（FLUX / LTX-2） | `ANTHROPIC_API_KEY`（或 `ant auth login`）+ `FAL_KEY` |

1. `cp .env.example .env`，填入密钥（`.env` 不会被提交；界面会实时检测，缺密钥时禁止开跑）。
2. 首次付费运行前，到 `https://fal.ai/models/<模型id>` 核对参数名，改 YAML 里的 `arguments` / `output`。
   换 Kling / Veo / Seedance 也只是改这三项。
3. 其它 OpenAI 兼容的大模型（DeepSeek、通义千问、OpenRouter…）用 `OpenAICompatChat` + `api_key_env` 接入，示例见 `cloud.yaml` 顶部注释。

后端实现：
- `backends/anthropic_chat.py`：官方 SDK；结构化 JSON 输出、图片输入、`effort` 控制思考深度，默认开启服务端拒答回退（`fallbacks: "default"`）。
- `backends/fal.py`：fal 队列 API（提交 → 轮询 → 取结果 → 下载）；本地图片以 data URI 内联上传；
  云端视频常只支持 6/8/10 秒，`duration_choices` 取能覆盖镜头的最短档，剪辑时再裁回分镜时长。

> 换模型 = 改 YAML。新增一种后端 = 继承 `backends/base.py` 里的 `ChatBackend / ImageBackend / VideoBackend`。

## 目录

```
src/vidagent/
  schemas.py            所有结构化数据
  core/                 config / context / cache / scheduler / tracing / store / util
  backends/             base, mock, openai_compat, comfyui, command, anthropic_chat, fal
  agents/               writers(编剧/分镜/提示词)  reviewers(选帧/质检)  editor(剪辑)
  pipelines/idea2video  主流水线
  cli.py                vidagent run / resume / status / ui
  server.py             Web API（任务队列、单镜头编辑、文件服务）
  web/                  前端单页（index.html / app.css / app.js，无需构建）
configs/                mock（测试） demo（演示） local（本地） hybrid（本地+云） cloud（全云端）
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
- [ ] 阶段 2：接入 ComfyUI + LTX-2.x，实测单镜头耗时；云端首跑核对参数与成本
- [ ] 阶段 3：TTS 配音（视频后端不出声时）、保留质检最高分版本、镜头间首尾帧衔接
- [x] 阶段 1.5：Web 审片界面（FastAPI + 原生前端）：进度、分镜墙、单镜头编辑重做、角色编辑、日志
- [ ] 阶段 4：评估集（固定 20–50 个创意自动打分回归）
- [ ] 阶段 5：MCP 服务端，暴露流水线给 Claude Code 等 Agent 调用；接入自训模型
