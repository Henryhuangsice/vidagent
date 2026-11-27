# ComfyUI 工作流模板

`configs/local.yaml` 期望这里有两个 **API 格式** 的工作流：

| 文件 | 用途 | 推荐模型 |
|---|---|---|
| `image_t2i.api.json` | 角色立绘 + 关键帧 | FLUX schnell / SDXL（量化版） |
| `video_i2v.api.json` | 首帧 → 视频 | LTX-2.x（带音频）/ Wan2.2-TI2V-5B / Kandinsky 6 Lite |

## 制作步骤

1. 在 ComfyUI 里搭好一个能跑通的图，手动出一次满意的结果。
2. 菜单 Workflow → **Export (API)**，保存到本目录。
3. 把要由 harness 控制的输入值替换成占位符：

| 占位符 | 类型 | 说明 |
|---|---|---|
| `"{{prompt}}"` / `"{{negative}}"` | str | 正向/负向提示词 |
| `"{{seed}}"` `"{{width}}"` `"{{height}}"` | int | 值**恰好**是占位符时会替换为数字 |
| `"{{fps}}"` `"{{frames}}"` `"{{duration}}"` | int/float | frames 已按 8n+1 / 4n+1 取整 |
| `"{{first_frame}}"` | str | 关键帧，自动上传后填入 LoadImage 的文件名 |
| `"{{ref_0}}"` `"{{ref_1}}"` | str | 角色参考图（IP-Adapter / 参考图节点用） |

占位符也可以嵌在长字符串里，如 `"masterpiece, {{prompt}}"`。

> 固定模板 + Agent 只填参数，比让 Agent 自己拼节点图稳定得多。
> 调试模板时也可以用官方 `comfy-mcp` 让 Claude Code 帮你改图，改好后再导出 API 版放这里。
