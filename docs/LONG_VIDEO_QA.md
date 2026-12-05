# 长视频问答 Agent · Long-Video QA Agent

> 中文在前，English below.
> 结果数字全部来自 `runs/lvqa/` 下的真实运行，复现命令见文末。

---

## 中文

### 1. 要解决什么问题

一段 30–60 分钟的视频，以 1 fps 计算就有 1,800–3,600 帧。8B 级别的 VLM 一次只能看几十帧，所以长视频问答的核心问题不是“看懂一帧”，而是：

1. **看哪里**：在几千帧里找到与问题相关的少数几秒（时序定位 / 检索）；
2. **看清楚**：在这些帧上提取可验证的视觉证据（证据提取）；
3. **知道什么时候够了**：证据不足时继续找，而不是凭语言先验猜。

本模块在 vidagent 原有的 harness 上搭建了一个长视频问答 Agent，并在 Video-MME 长视频子集上与标准基线做了等预算对比和 Bad Case 分析。

### 2. 这个领域的人通常怎么做

| 方面 | 常见做法 | 本项目的选择 |
|---|---|---|
| 评测数据 | Video-MME（CVPR 2025，900 个视频 × 3 题，按时长分短/中/长，12 种任务类型）、LongVideoBench、MLVU、LVBench、EgoSchema | **Video-MME long**：公开、无需申请；时长 30–60 分钟；带任务类型标签，便于做分类型分析。LongVideoBench 需要登录并接受条款，留作下一步 |
| 基线 | 均匀采样 N 帧直接问 VLM；**无视频的 blind 基线**（衡量题目本身泄露多少答案） | blind、uniform-16、uniform-32（与 Agent 帧数相同的对照组） |
| 检索 | CLIP / SigLIP 文本—帧相似度；字幕 BM25；先粗后细的分层搜索（VideoTree）；迭代式“找帧—判断—再找”（VideoAgent、Deep Video Discovery 等 agentic search） | SigLIP 2 检索 + 镜头级聚合 + 时间 NMS；Grounder 判断证据是否充分并给出新的查询或聚焦窗口；可选字幕 BM25 |
| 统计 | 小样本下必须给置信区间；方法间比较要用**配对**检验（同一批题） | bootstrap 95% CI；配对 bootstrap + 精确 McNemar 检验 |
| 误差分析 | 把错误归因到检索、感知、推理、时序、需音频、题目歧义 | 自动信号（过度自信、提前停止、相对对照组的输赢）+ 逐题查看 Agent 看过的帧（contact sheet）后人工标注 |

### 3. 架构

```
问题 + 选项
   │
   ▼
plan ──► overview ──► ground ──┬──► answer ──► 字母 + 证据时间戳
            (16 帧均匀)        │
                    ▲          │ 证据不足且还有轮数
                    └─ search ◄┘  (SigLIP 检索 8 帧，可限定聚焦窗口)
```

| 节点 | 做什么 | 为什么这样做 |
|---|---|---|
| **index**（每个视频一次） | ffmpeg 硬解 1 fps 抽帧 → SigLIP 2 图像向量 → 用相邻帧向量距离切镜头（中位数 + k·MAD 自适应阈值，超长镜头切分） | 不需要额外的全帧率解码（PySceneDetect 处理一小时 30 fps 视频要解码约 10.8 万帧）；索引缓存在磁盘，同一视频的 3 道题共用 |
| **plan** | Planner 把问题改写成 2–6 条“画面描述”式查询，并判断题型（局部/全局/时序/计数）、是否需要读字 | 问句不是好的检索查询；按选项分别写查询能覆盖“哪个选项出现过”的题 |
| **overview** | 均匀 16 帧给出全片粗地图 | 全局题（主题、概要）常在这一步就能回答；局部题由此得到候选时间段 |
| **search** | 多查询取最大分 → 每个镜头只取最佳帧 → 时间 NMS（与已看帧相距 ≥ 8 s）；有聚焦窗口时在窗口内细搜 | 不做镜头聚合和 NMS 时，长视频的 top-k 往往是同一镜头的相邻 k 帧 |
| **ground** | Grounder（VLM）读新帧，记录带时间戳的观察、判断证据是否充分、给出下一轮查询与聚焦窗口 | 把“找”和“答”分开：每一步的输出都是可校验的结构化 JSON，证据可追溯到具体时间 |
| **answer** | Answerer 看有证据的帧（加检索分最高的帧）和观察日志，输出字母、置信度与引用时间戳 | 与基线使用**同一个 Answerer 提示词**，各方法只在“看到哪些帧”上不同 |

**harness 在这里起的作用**：三个 Agent 都继承原有的 `Agent.ask`，即 Pydantic 校验加带错误信息的重问、内容寻址缓存和 JSONL trace。模型通过 YAML 的 `class_path` 配置，同一个 VLM 可以扮演三个角色，也能分别换成不同模型。原 harness 的 `Context` 只改了一处：允许传入不同的必需角色集合。

**等预算**：Agent 最多看 16 + 2 × 8 = 32 个不同的帧，因此 uniform-32 是公平对照。报告里同时列出每题实际看到的帧数、VLM 调用次数、prompt token 数和延迟。

### 4. 实验设置

- **数据**：Video-MME long 中按领域分层抽取 20 个视频（seed 0，各领域按比例分配名额，再取各自打乱后的前缀，所以 20 个视频是 30 个视频子集的前缀），每个视频的 3 道题全部保留，共 60 题。
- **模型**：Qwen3-VL-8B-Instruct（MLX 4-bit，本地 M4 Pro 48 GB 运行，temperature 0）；检索用 SigLIP 2 base-patch16-384。
- **设置**：不使用字幕，即 Video-MME 的 “w/o subs” 设置，只考察视觉。
- **下载**：Video-MME 的视频分在 20 个约 5 GB 的 zip 里。我们通过 HTTP Range 先读 zip 的中央目录，再只下载需要的成员，没有下载全部约 100 GB。zip 和模型文件取自 ModelScope 的镜像，逐个与 Hugging Face 记录的 sha256 核对一致。
- **调参纪律**：设计在第一个视频的 3 道题上冒烟测试后就冻结，没有在测试题上调提示词或阈值。

### 5. 结果（开发集：Video-MME long，20 个视频，60 题，不用字幕）

| 方法 | 准确率 | 95% CI | 每题帧数 | VLM 调用/题 | Prompt tokens/题 | 延迟/题 |
|---|---|---|---|---|---|---|
| blind（不看视频） | 31.7% | 20.0–43.3% | 0 | 1.0 | 258 | 4 s |
| uniform-16 | 45.0% | 31.7–58.3% | 15 | 1.0 | 3,914 | 28 s |
| uniform-32 | **55.0%** | 41.7–66.7% | 31 | 1.0 | 7,579 | 51 s |
| Agent v1 | 43.3% | 31.7–56.7% | 22 | 3.7 | 12,282 | 101 s |

（每题帧数 15 和 31：有一道题在两种 uniform 方法下都因 JSON 解析失败被计为答错，帧数记 0。）

配对比较（Agent v1 减基线，同一批 60 题）：

| 基线 | Δ 准确率 | 95% CI | Agent 对 / 基线错 | Agent 错 / 基线对 | McNemar p |
|---|---|---|---|---|---|
| blind | +11.7 | −1.7 ~ +25.0 | 12 | 5 | 0.143 |
| uniform-16 | −1.7 | −11.7 ~ +8.3 | 4 | 5 | 1.000 |
| uniform-32 | −11.7 | −25.0 ~ +1.7 | 5 | 12 | 0.143 |

**结论：第一版 Agent 没有超过同等帧数的均匀采样。** 它平均只看了 22 帧，却花了约 1.6 倍的 token 和 2 倍的时间。和 uniform-32 的差距在统计上不显著（p = 0.14），但方向一致：在 60 题里，Agent 赢 5 题、输 12 题。这个负结果正好说明了瓶颈在哪里，下面的 Bad Case 分析和 v2 改进都基于它。

### 6. Bad Case 分析

先用自动信号筛一遍，再逐题查看 Agent 实际看过的所有帧（contact sheet，绿框是交给 Answerer 的帧），给 Agent 答错的 34 题每题标一个主因。标注由一人完成，逐题理由见 [`docs/results/lvqa-dev/badcase_labels.json`](results/lvqa-dev/badcase_labels.json)。

| 主因 | 题数 | 其中 uniform-32 也答错 | 说明 |
|---|---|---|---|
| needs_audio（需要听） | **11** | 8 | 答案在旁白或对话里，例如“演讲者预计多少年内发现外星生命”“911 电话的内容”。不用字幕时，任何纯视觉方法都只能猜 |
| retrieval_miss（没找到） | 5 | 3 | 关键画面不在 Agent 看过的帧里，其中 3 题是因为**提前停止，根本没去检索** |
| reasoning（推理） | 5 | 3 | 否定句（“哪一步**不是**她自己做的”）、“以上都是”等选项处理错误，或剧情推断不出来 |
| counting（计数） | 4 | 3 | 跨整段视频计数（魔术有几段、暂停了几次），稀疏采样天然不擅长 |
| perception（看错） | 4 | 2 | 低分辨率下读不清图表，读成了另一队的计分牌，水花大小判断不出 |
| temporal（时序） | 2 | 1 | 回答的是错误时间段的内容（题目问“开头部分”，却按全片排序） |
| evidence_ignored（看到了却没用） | 1 | 1 | 火箭画面已经交给了 Answerer，它仍说“视频里没有火箭”，被概览阶段写下的旧笔记带偏 |
| ambiguous（题目歧义） | 1 | 1 | |
| format_failure（输出格式） | 1 | 0 | JSON 截断；temperature 为 0 时，3 次重试在同一个字符处失败 |

两个典型案例：

- **651-1**（座头鲸为什么来夏威夷）：Planner 把题目判成“全局题”，概览后 Grounder 自评“证据充分”，于是 Agent 只看了 16 帧均匀帧就作答，理由是“视频里没有出现鲸”。实际上，用 SigLIP 检索“a humpback whale underwater”，前 4 条结果全部落在 00:00:38–00:03:02，都是鲸（见下图）。也就是说，检索能力是够的，问题出在路由：Agent 跳过了检索。

  ![检索命中的鲸鱼帧](media/lvqa/651-1-whale-retrieved.jpg)

- **652-2**（火箭的主要作用）：检索找到了火箭（00:41:38、00:43:18、00:43:42），其中两帧还交给了 Answerer，但回答依然是“没有火箭”。

  ![652-2 Agent 看过的所有帧](media/lvqa/652-2-contact-sheet.jpg)

自动信号印证了上面的结论：

- **概览就停**：70% 的题在概览后被判为“证据充分”。
- **自评置信度没有区分度**：置信度 ≥ 0.9 的题准确率只有 22/45（49%），23 道错题是高置信。
- **按题型**：Planner 判为局部题的只对 7/19，判为全局题的对 15/29，计数题只对 1/6。

**归因小结：**

| 类型 | 题数 | 怎么改 |
|---|---|---|
| Agent 自身能修的：retrieval_miss 中因提前停止导致的 3 题、evidence_ignored、format_failure | 约 5 | 改路由和提示词 |
| 需要换信息源的：needs_audio | 11 | 加字幕或 ASR |
| 模型能力瓶颈：counting、perception、reasoning | 13 | 需要专门的工具（计数器、高分辨率放大），或更强的模型 |

### 6.1 v2 改进与留出集验证

v2 的每一项改动只针对上面能归因到 Agent 自身的问题：

| 改动 | 对应的 Bad Case | 实现 |
|---|---|---|
| 不再信任“证据充分”的自评，强制用满 32 帧 | retrieval_miss（提前停止）、自评失准 | `AgentParams.trust_sufficiency=False` |
| Answerer 只拿逐帧观察，不拿概览阶段的总结，并明确“帧优先于笔记” | evidence_ignored | `answer_notes="observations"` |
| 输出被截断时保留完整前缀；重试时不回显坏输出并要求缩短（见下文“格式失败的真正原因”） | format_failure | harness `Agent.ask` + `repair_truncated_json`（对视频生成流水线同样生效） |
| 字幕变体（BM25 检索字幕窗口） | needs_audio | `agent-v2+subs`、`uniform-32+subs` |

为避免在看过答案的题上调参，v2 只在**留出集**上评测：同一个嵌套子集中第 21–30 个视频（30 题），这些视频的题目在设计和调参过程中都没有看过。

**留出集结果（Video-MME long，10 个视频，30 题，每种方法 30 题全部计分，0 个格式错误）**

| 方法 | 准确率 | 95% CI | 帧/题 | VLM 调用/题 | Prompt tokens/题 | 延迟/题 |
|---|---|---|---|---|---|---|
| blind | 36.7% | 20.0–53.3 | 0 | 1.0 | 272 | 3 s |
| uniform-32 | 46.7% | 30.0–63.3 | 32 | 1.0 | 7854 | 44 s |
| agent v1 | 50.0% | 33.3–66.7 | 23 | 3.9 | 13248 | 85 s |
| agent v2 | 53.3% | 36.7–70.0 | 32 | 2.1* | 9264* | 56 s* |
| uniform-32 + 字幕 | 53.3% | 36.7–70.0 | 32 | 1.1 | 8913 | 50 s |
| agent v2 + 字幕 | **56.7%** | 36.7–73.3 | 32 | 4.0 | 18785 | 113 s |

\* v2 的 Planner 调用和概览阶段的 Grounder 调用与 v1 完全相同，命中了内容寻址缓存，所以表中的调用数、token 和延迟偏低。不走缓存时，v2 的成本应接近 agent v2 + 字幕去掉字幕部分（约 4 次调用/题）。

配对比较（同一批题，配对 bootstrap + 精确 McNemar）：

| 比较 | Δ 准确率 | 95% CI | 赢 / 输 | p |
|---|---|---|---|---|
| agent v1 − uniform-32 | +3.3 | −10.0 – +16.7 | 3 / 2 | 1.00 |
| agent v2 − uniform-32 | +6.7 | −10.0 – +26.7 | 5 / 3 | 0.73 |
| agent v2 − agent v1 | +3.3 | −10.0 – +16.7 | 3 / 2 | 1.00 |
| agent v2 − blind | +16.7 | −6.7 – +40.0 | 9 / 4 | 0.27 |
| agent v2+字幕 − uniform-32+字幕 | +3.3 | −13.3 – +20.0 | 4 / 3 | 1.00 |

**怎么读这组数字：**

- **v2 的方向是对的，但没有统计显著性。** 留出集上 v2 比 v1 高 3.3 个点，比同帧数的 uniform-32 高 6.7 个点；但 30 题的置信区间约 ±17 个点，所有配对比较都不显著。诚实的结论是：“v2 不比均匀采样差，可能略好”，而不是“v2 赢了”。
- **v1 在两个划分上表现不一致。** 开发集上 v1 比 uniform-32 低 11.7 个点，留出集上反而高 3.3 个点。合起来 90 题：v1 41/90，uniform-32 47/90。差异主要来自题目本身的波动，这也说明只看 20 个视频就下结论是危险的。
- **字幕的收益最稳定。** 两种方法加字幕后都提升约 3–7 个点，符合 Bad Case 分析中 needs_audio 占比最高（11/34）的判断。
- **成本。** 在同等 32 帧下，Agent 的 token 是 uniform-32 的约 1.7–2.1 倍，延迟约 2 倍。

**评测过程中发现并修正的两个问题（如实记录）：**

1. **留出集划分 bug。** `subset()` 按领域分组排列视频，n=20 的集合虽然包含在 n=30 的集合里，但并不是它的前 20 个元素。第一次运行用 `--offset 20` 直接切片，结果 10 个“留出”视频里有 6 个其实是开发集视频。现在 `--offset N` 改为排除 N 视频子集中的所有视频，并新增测试保证两个划分不重叠。那次错误运行没有浪费：6 个重复视频上的 54 个预测中，53 个与开发集运行完全一致（唯一的不同是一次格式失败），这顺带验证了整条流水线可以复现。表中结果只来自 10 个真正的留出视频。
2. **格式失败的真正原因。** 开发集阶段推测是“重复循环”，所以 v2 先尝试在重试时提高温度。但这个修法无效：0.3 和 0.6 温度下的输出逐字节相同。复现 747-2 后发现：模型在 rationale 里逐帧列举比分，超出 `max_tokens=1024` 后被截断；而重试时把这段被截断的输出作为 assistant 消息回显给模型，模型就原样照抄，所以温度再高也没用。真正的修复有两点：
   - 输出被截断时，如果完整前缀已经满足 schema（答案字段在前面），就用 `repair_truncated_json` 恢复后直接采用；
   - 否则重试时不回显坏输出，而是在原始请求后附上“缩短回复”的要求。
   修复只在解析失败后才生效，原本能解析的输出完全不变，所以不影响已有结果。修复后留出集 180 次评测里有 4 次截断被成功恢复，错误数为 0。


### 7. 局限

- **样本量小**：60 题的 95% 置信区间约为 ±12 个百分点，30 题的留出集约为 ±17 个百分点；开发集和留出集上 v1 的结论方向相反，就是样本量不足的直接体现。按任务类型拆分后每类只有几道题，只能当作方向性参考。
- **模型较小**：只评测了一个本地 8B 模型，结论不一定能推广到更大的模型。
- **没有证据时间标注**：Video-MME 不提供证据时间戳，检索命中率无法自动计算，只能人工查看。
- **硬件条件**：所有数据都来自同一台笔记本，延迟数字只在这台机器上有意义。

### 8. 后续计划

1. **评测**：
   - 扩到 100 个以上视频并加入 medium 时长，让置信区间缩到能区分 3–5 个点的差异。
   - 在 LongVideoBench 上复现。它需要接受许可条款，要由你本人在 Hugging Face 上申请。
2. **计数与时序工具**：
   - 按镜头做密集采样，并为每个镜头生成描述（caption memory），覆盖计数题和“开头/结尾”这类时序限定。
   - Planner 识别出时间限定词后，直接把检索范围限制在对应时间窗口。
3. **看清楚**：OCR 和图表题自动走高分辨率放大。目前只在 Planner 判定 `needs_text` 时启用，判定本身会出错。
4. **听**：用 Whisper（本机已有 whisper-large-v3-turbo）给没有字幕的视频生成转写，作为一个工具交给 Agent 调用。
5. **校准**：用多次采样的一致性或答案 logprob 代替模型自报的置信度，再决定何时提前停止，在“准确率—成本”曲线上找停止阈值。
6. **更强的模型对照**：换用更大的 VLM（如 Qwen3-VL-32B 或云端模型），区分“框架的问题”和“模型能力的问题”。


---

## English

### 1. Problem

A 30–60 minute video holds 1,800–3,600 frames at 1 fps; an 8B VLM can look at a few dozen. Long-video QA is therefore mostly about **where to look** (temporal grounding / retrieval), **reading what is there** (visual evidence extraction) and **knowing when the evidence is enough**. This module builds a long-video QA agent on the existing vidagent harness and evaluates it on a Video-MME long-video subset against standard baselines at an equal frame budget, followed by a bad-case analysis.

### 2. How the field approaches it

- **Benchmarks.** Video-MME (900 videos × 3 MCQs, short/medium/long, 12 task types), LongVideoBench, MLVU, LVBench, EgoSchema. We use **Video-MME long**: it is openly downloadable and carries task-type labels for per-type analysis. LongVideoBench needs a gated sign-up, so it is left for later.
- **Baselines.** Uniform-N frames straight into the VLM, plus a **blind** (no video) run that measures how much the question and options alone give away.
- **Retrieval.** CLIP/SigLIP text-to-frame similarity, subtitle BM25, coarse-to-fine trees (VideoTree), and iterative search-judge-search loops (VideoAgent, Deep Video Discovery).
- **Statistics.** Small subsets need confidence intervals. Methods are compared **paired** on the same questions, using a paired bootstrap and an exact McNemar test.
- **Error analysis.** Each failure is attributed to retrieval, perception, reasoning, temporal order, audio dependence or annotation ambiguity.

### 3. Architecture

`plan → overview (16 uniform frames) → ground → [search (8 SigLIP-retrieved frames, optionally inside a focus window) → ground]* → answer`

| Step | Role |
|---|---|
| **Index** (once per video) | ffmpeg hardware-decoded 1 fps frames, SigLIP 2 image embeddings, and shots cut where consecutive embeddings jump (median + k·MAD, long shots split). The index is cached on disk and shared by a video's three questions. |
| **Plan** | Rewrites the question into visual search queries and a question kind. |
| **Search** | Max over queries, best frame per shot, and temporal NMS against already-seen frames. |
| **Ground** | Logs timestamped observations, decides sufficiency, proposes next queries or a focus window. |
| **Answer** | Uses the same Answerer prompt as the baselines, so methods differ only in which frames the model sees. |

All three agents are harness `Agent`s: Pydantic-validated JSON with feedback retries, a content-addressed cache and JSONL traces. Backends are set in YAML. The agent sees at most 32 distinct frames, so **uniform-32 is the equal-budget control**.

### 4. Setup

- **Questions:** 20 Video-MME long videos, domain-stratified with seed 0 and nested inside the 30-video subset. All 3 questions per video are kept, 60 questions in total.
- **Models:** Qwen3-VL-8B-Instruct (MLX 4-bit, local, temperature 0) and SigLIP 2 base for retrieval.
- **Setting:** no subtitles (the "w/o subs" setting).
- **Download:** videos are pulled out of the 5 GB zips with HTTP range reads. The ModelScope mirror copies were verified against Hugging Face's sha256.
- **Tuning:** the design was frozen after a 3-question smoke test, with no tuning on test questions.

### 5. Results (dev split: Video-MME long, 20 videos, 60 questions, no subtitles)

| Method | Acc | 95% CI | Frames/q | VLM calls/q | Prompt tokens/q | Latency/q |
|---|---|---|---|---|---|---|
| blind | 31.7% | 20.0–43.3% | 0 | 1.0 | 258 | 4 s |
| uniform-16 | 45.0% | 31.7–58.3% | 15 | 1.0 | 3,914 | 28 s |
| uniform-32 | **55.0%** | 41.7–66.7% | 31 | 1.0 | 7,579 | 51 s |
| Agent v1 | 43.3% | 31.7–56.7% | 22 | 3.7 | 12,282 | 101 s |

Paired against uniform-32, Agent v1 is −11.7 points (95% CI −25.0 to +1.7). It wins 5 questions and loses 12 (McNemar p = 0.14). Against blind it is +11.7 points (p = 0.14). **The first agent does not beat equal-budget uniform sampling.** It looks at fewer frames (22) at roughly 1.6× the tokens and 2× the latency.

### 6. Bad-case analysis

Every one of the 34 agent failures was labelled with a single root cause after inspecting all frames the agent saw. Labels and notes are in `docs/results/lvqa-dev/badcase_labels.json`.

| Cause | n | uniform-32 also wrong |
|---|---|---|
| needs_audio (answer is in speech/narration) | **11** | 8 |
| retrieval_miss (3 of 5 because the agent **never searched**) | 5 | 3 |
| reasoning (negation, "all of the above", plot) | 5 | 3 |
| counting across the whole video | 4 | 3 |
| perception (low-res charts, wrong scoreboard) | 4 | 2 |
| temporal (wrong segment of the video) | 2 | 1 |
| evidence_ignored (retrieved frames shown, still "no rocket") | 1 | 1 |
| ambiguous | 1 | 1 |
| format_failure (identical JSON truncation on all 3 retries at T = 0) | 1 | 0 |

The automatic signals agree with the labels:

- **Early stopping.** The overview was judged "sufficient" on 70% of questions.
- **Confidence is not informative.** Accuracy at confidence ≥ 0.9 is 22/45.
- **By planned kind.** "local" questions score 7/19 and "counting" 1/6.

Two cases illustrate the agent-specific failures:

- **651-1 (whales).** The agent answered from the overview after the planner called the question "global". Yet SigLIP retrieval puts whales in its top 4 at 00:00:38–00:03:02.
- **652-2 (rocket).** Retrieved rocket frames reached the Answerer, which still answered "no rocket", anchored by stale overview notes.

### 6.1 v2 and held-out validation

v2 changes only the agent-attributable causes:

- **Ignore self-reported sufficiency.** The agent always uses the full 32-frame budget.
- **Observations-only notes.** The Answerer gets per-frame observations, not overview summaries, and is told that frames override notes.
- **Truncation handling (harness).** A cut-off reply keeps its complete prefix when that already satisfies the schema; otherwise the retry asks for a shorter reply without echoing the broken one (see "What format failures really were" below).
- **Subtitles.** A BM25 subtitle variant targets the needs_audio share.

To avoid tuning on seen questions, v2 is evaluated only on the **held-out** videos 21–30 of the nested subset (30 questions).

**Held-out results (Video-MME long, 10 videos, 30 questions; every method scored on all 30, zero format errors)**

| Method | Acc | 95% CI | Frames/q | VLM calls/q | Prompt tokens/q | Latency/q |
|---|---|---|---|---|---|---|
| blind | 36.7% | 20.0–53.3 | 0 | 1.0 | 272 | 3 s |
| uniform-32 | 46.7% | 30.0–63.3 | 32 | 1.0 | 7854 | 44 s |
| agent v1 | 50.0% | 33.3–66.7 | 23 | 3.9 | 13248 | 85 s |
| agent v2 | 53.3% | 36.7–70.0 | 32 | 2.1* | 9264* | 56 s* |
| uniform-32 + subs | 53.3% | 36.7–70.0 | 32 | 1.1 | 8913 | 50 s |
| agent v2 + subs | **56.7%** | 36.7–73.3 | 32 | 4.0 | 18785 | 113 s |

\* v2 shares its planner and overview-grounder calls with v1 byte for byte, so they hit the content-addressed cache. Its cost columns are therefore understated; uncached it costs about 4 calls per question.

Paired comparisons (same questions; paired bootstrap and exact McNemar):

| Comparison | Δ acc | 95% CI | wins / losses | p |
|---|---|---|---|---|
| agent v1 − uniform-32 | +3.3 | −10.0 – +16.7 | 3 / 2 | 1.00 |
| agent v2 − uniform-32 | +6.7 | −10.0 – +26.7 | 5 / 3 | 0.73 |
| agent v2 − agent v1 | +3.3 | −10.0 – +16.7 | 3 / 2 | 1.00 |
| agent v2 − blind | +16.7 | −6.7 – +40.0 | 9 / 4 | 0.27 |
| agent v2+subs − uniform-32+subs | +3.3 | −13.3 – +20.0 | 4 / 3 | 1.00 |

**Reading the numbers:**

- **v2 points the right way but is not significant.** On held-out videos v2 is +3.3 over v1 and +6.7 over the equal-frame uniform-32. With n = 30 the CI is about ±17 points, so the honest claim is "no worse than uniform sampling, possibly better", not "v2 wins".
- **v1 is unstable across splits.** It was −11.7 vs uniform-32 on dev and +3.3 on held-out. Pooled over 90 questions: v1 41/90, uniform-32 47/90. Question-level variance dominates at this scale.
- **Subtitles are the most consistent gain.** They add about 3–7 points to both methods, matching needs_audio as the largest bad-case bucket (11/34).
- **Cost.** At equal frames the agent costs about 1.7–2.1× the tokens and about 2× the latency.

**Two problems found and fixed during evaluation:**

1. **Held-out split bug.** `subset()` lists videos grouped by domain, so the n=20 set is contained in n=30 but is not its first 20 entries. The first held-out run sliced with `--offset 20` and 6 of its 10 videos were dev videos. `--offset N` now excludes the N-video subset's videos, and a test asserts the splits are disjoint. The mistaken run doubled as a reproducibility check: 53 of 54 predictions on the 6 repeated videos matched the dev run exactly (the one difference was a format failure). The table uses only the 10 true held-out videos.
2. **What format failures really were.** On dev they looked like repetition loops, so v2 first tried a rising retry temperature. That did not work: outputs at 0.3 and 0.6 were byte-identical. Reproducing 747-2 showed the model enumerating every frame's score in its rationale until `max_tokens=1024` cut it off. The retry then echoed that truncated reply back as an assistant turn, and the model copied it verbatim whatever the temperature. The fix has two parts:
   - if the complete prefix of a cut-off reply already satisfies the schema (the answer fields come first), `repair_truncated_json` recovers it;
   - otherwise the retry appends a "be shorter" instruction to the original request instead of echoing the broken reply.
   It only runs after a parse failure, so replies that already parsed are unchanged. After the fix, 4 of 180 held-out calls were salvaged and none failed.


### 7. Limitations

- **Small sample.** n = 60 gives about ±12 points of 95% CI and the n = 30 held-out about ±17; v1 flipping sign between splits is the symptom, and per-task-type numbers are indicative only.
- **One model.** Only one local 8B model was evaluated.
- **No retrieval scoring.** Video-MME has no evidence timestamps, so retrieval hit rate needs human inspection.
- **One machine.** Latencies come from a single laptop.

### 8. Next steps

1. **Evaluation.** Scale to 100+ videos plus the medium split, so the CI can resolve 3–5 point differences, and replicate on LongVideoBench (gated sign-up).
2. **Counting and temporal tools.** Per-shot captions (caption memory) for counting and "opening/latter part" constraints. Time-window constraints from the planner.
3. **Reading.** Automatic hi-res zoom for charts and OCR, not only when the planner says `needs_text`.
4. **Listening.** Whisper transcripts as a tool, for videos without subtitles.
5. **Calibration.** Stop early on sample agreement or answer log-probs instead of self-reported confidence, with the threshold chosen on an accuracy-cost curve.
6. **A stronger VLM control.** Separate framework limits from model limits.


---

### 复现 · Reproduce

```bash
uv sync --extra longvideo
python scripts/mirror_fetch.py mlx-community/Qwen3-VL-8B-Instruct-4bit ~/Desktop/vidagent-data/models
python scripts/mirror_fetch.py google/siglip2-base-patch16-384 ~/Desktop/vidagent-data/models
vidagent lvqa fetch -c configs/lvqa_mlx.yaml
vidagent lvqa run   -c configs/lvqa_mlx.yaml -m blind uniform-16 uniform-32 agent
vidagent lvqa report runs/lvqa
# held-out split (videos of the 30-video subset that are not in the 20-video dev subset)
vidagent lvqa run   -c configs/lvqa_mlx.yaml --n-videos 30 --offset 20 --out runs/lvqa-heldout \
  -m blind uniform-32 agent agent-v2 uniform-32+subs agent-v2+subs
```
