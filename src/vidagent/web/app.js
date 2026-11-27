/* vidagent web UI — vanilla JS, no build step. */
const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const STAGE_LB = { script: "剧本", storyboard: "分镜", prompts: "提示词", portraits: "角色立绘", keyframes: "关键帧", animate: "生成视频", review: "质检", edit: "剪辑" };
const STATUS_LB = { planned: "待处理", prompted: "已写提示词", keyframed: "已出关键帧", animated: "待质检", approved: "已通过", needs_review: "需复查" };
const CFG_LB = { demo: "演示模式", local: "本地模型", cloud: "云端 API", hybrid: "本地 + 云端" };
const CFG_NOTE = {
  demo: "离线演示：模拟后端，不加载任何模型，约 20 秒跑完全流程。",
  local: "全部在本机运行：LM Studio（文本/视觉）+ ComfyUI（图像/视频），免费、私密，速度取决于你的 Mac。",
  cloud: "Claude 负责编剧、分镜和质检，fal.ai 生成图像和视频。按调用计费，一支 4 镜短片约 1–2 美元。",
  hybrid: "本地 Qwen 写剧本和质检（免费），fal.ai 生成图像和视频（计费）。",
};
const STATE_LB = { queued: "排队中", running: "生成中", paused: "已暂停", done: "已完成", error: "出错", idle: "未完成" };
const EXAMPLES = [
  "一个女孩在雨后的街道找回走失的橘猫",
  "未来城市里送外卖的机器人第一次看见雪",
  "老爷爷在海边教孙女放风筝，风筝飞向晚霞",
  "深夜便利店里，店员和一只迷路的狐狸",
];
const ICON = {
  check: '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  play: '<svg viewBox="0 0 24 24"><path d="M7 5l12 7-12 7z" fill="currentColor" stroke="none"/></svg>',
  dice: '<svg viewBox="0 0 24 24"><rect x="4" y="4" width="16" height="16" rx="3"/><circle cx="9" cy="9" r="1" fill="currentColor"/><circle cx="15" cy="15" r="1" fill="currentColor"/><circle cx="15" cy="9" r="1" fill="currentColor"/><circle cx="9" cy="15" r="1" fill="currentColor"/></svg>',
  save: '<svg viewBox="0 0 24 24"><path d="M4 12a8 8 0 1 0 2.3-5.6M4 4v4h4"/></svg>',
  dl: '<svg viewBox="0 0 24 24"><path d="M12 4v11m0 0l-4-4m4 4l4-4M5 20h14"/></svg>',
  x: '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>',
};

const S = { projects: [], configs: [], cur: null, data: null, sig: "", tab: "shots", timer: null, cfg: "demo", pause: false, drawer: null };

async function api(path, opts = {}) {
  const r = await fetch(path, { method: opts.method || "GET", headers: { "Content-Type": "application/json" }, body: opts.body ? JSON.stringify(opts.body) : undefined });
  if (!r.ok) {
    let m = r.statusText;
    try { m = (await r.json()).detail || m; } catch {}
    throw new Error(m);
  }
  return r.json();
}

function toast(msg, err = false) {
  const t = document.createElement("div");
  t.className = "toast" + (err ? " err" : "");
  t.textContent = msg;
  $("#toasts").appendChild(t);
  setTimeout(() => t.remove(), 3200);
}

const fileUrl = (path, v) => (path ? `/files/${S.cur}/${path}?v=${encodeURIComponent(v || "")}` : "");
const running = () => ["queued", "running"].includes(S.data?.job?.state);

/* ---------------------------------------------------------------- sidebar */
async function loadProjects() {
  try { S.projects = await api("/api/projects"); } catch { S.projects = []; }
  const nav = $("#projectList");
  if (!S.projects.length) { nav.innerHTML = '<div class="empty-side">还没有项目，从一个创意开始吧。</div>'; return; }
  nav.innerHTML = S.projects.map((p) => `
    <a class="project-item ${p.id === S.cur ? "active" : ""}" href="#/p/${p.id}">
      <span class="dot ${p.state}"></span>
      <div><div class="pt">${esc(p.title)}</div><div class="ps">${esc(p.id.slice(4, 13).replace("-", " "))} · ${STATE_LB[p.state] || ""}</div></div>
    </a>`).join("");
}

/* -------------------------------------------------------------- new view */
async function renderNew() {
  S.cur = null; S.data = null; stopPoll(); loadProjects();
  try { S.configs = await api("/api/configs"); } catch {}
  const order = ["demo", "local", "hybrid", "cloud"];
  const cfgs = S.configs.filter((c) => c.name !== "mock").sort((a, b) => (order.indexOf(a.name) + 1 || 99) - (order.indexOf(b.name) + 1 || 99));
  $("#main").innerHTML = `
  <div class="hero fade-in">
    <div class="eyebrow"><b></b>编剧 · 分镜 · 关键帧 · 视频 · 质检 · 剪辑，全流程多 Agent 协作</div>
    <h1>一句话，<em>拍成一支短片</em></h1>
    <p class="lead">描述你的创意。导演 Agent 写剧本、分镜师拆镜头、提示词工程师写画面，评审 Agent 逐镜质检，不合格自动重拍，最后剪成成片。</p>
    <div class="composer">
      <textarea id="idea" placeholder="例如：一个女孩在雨后的街道找回走失的橘猫……"></textarea>
      <div class="composer-bar">
        <div class="seg" id="cfgSeg">${cfgs.map((c) => `<button data-c="${c.name}" class="${c.name === S.cfg ? "on" : ""}" title="${esc(c.description)}">${esc(CFG_LB[c.name] || c.name)}${c.missing_keys.length ? '<i class="keydot"></i>' : ""}</button>`).join("")}</div>
        <label class="toggle"><input type="checkbox" id="pause" ${S.pause ? "checked" : ""}/><i></i>分镜后暂停，先让我审阅</label>
        <div class="spacer"></div>
        <button class="btn primary" id="go">开始创作 <svg viewBox="0 0 24 24"><path d="M5 12h14m-5-5l5 5-5 5"/></svg></button>
      </div>
      <div class="cfg-note" id="cfgNote"></div>
    </div>
    <div class="chips">${EXAMPLES.map((e) => `<button class="chip">${esc(e)}</button>`).join("")}</div>
    <div class="features">
      <div class="feature"><h4>角色一致性</h4><p>先生成角色立绘作为参考，关键帧多候选由视觉模型择优。</p></div>
      <div class="feature"><h4>自动质检重拍</h4><p>评审 Agent 给每个镜头打分，不达标就改写提示词重新生成。</p></div>
      <div class="feature"><h4>只重做改动的部分</h4><p>改一个镜头的动作或提示词，其它镜头原样保留，秒级续跑。</p></div>
    </div>
  </div>`;
  const ta = $("#idea");
  ta.focus();
  document.querySelectorAll(".chip").forEach((c) => (c.onclick = () => { ta.value = c.textContent; ta.focus(); }));
  const showNote = () => {
    const c = S.configs.find((x) => x.name === S.cfg);
    const miss = c?.missing_keys || [];
    $("#cfgNote").innerHTML = `<span>${esc(CFG_NOTE[S.cfg] || c?.description || "")}</span>` +
      (miss.length ? `<span class="warn">缺少密钥 <code>${miss.map(esc).join("</code> <code>")}</code>：复制 <code>.env.example</code> 为 <code>.env</code> 填入即可，无需重启。</span>` : "");
    $("#go").disabled = miss.length > 0;
  };
  document.querySelectorAll("#cfgSeg button").forEach((b) => (b.onclick = async () => {
    S.cfg = b.dataset.c;
    document.querySelectorAll("#cfgSeg button").forEach((x) => x.classList.toggle("on", x === b));
    try { S.configs = await api("/api/configs"); } catch {}  // re-check keys (user may have just edited .env)
    showNote();
  }));
  showNote();
  $("#pause").onchange = (e) => (S.pause = e.target.checked);
  const go = async () => {
    const idea = ta.value.trim();
    if (!idea) { toast("先写一句创意吧"); return; }
    $("#go").disabled = true;
    try {
      const { id } = await api("/api/projects", { method: "POST", body: { idea, config: S.cfg, until: S.pause ? "storyboard" : null } });
      location.hash = `#/p/${id}`;
    } catch (e) { toast(e.message, true); $("#go").disabled = false; }
  };
  $("#go").onclick = go;
  ta.onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) go(); };
}

/* ---------------------------------------------------------- project view */
function stopPoll() { clearInterval(S.timer); S.timer = null; }

async function openProject(id) {
  if (S.cur !== id) { S.tab = "shots"; S.sig = ""; }
  S.cur = id;
  stopPoll();
  await refresh(true);
  S.timer = setInterval(() => refresh(false), 1000);
}

async function refresh(force) {
  let d;
  try { d = await api(`/api/projects/${S.cur}`); } catch (e) { if (force) $("#main").innerHTML = `<div class="wrap"><div class="banner error"><div class="bt">${esc(e.message)}</div></div></div>`; return; }
  const sig = JSON.stringify(d);
  if (!force && sig === S.sig) return;
  const wasRunning = running();
  S.data = d; S.sig = sig;
  renderProject(force);
  if (force || wasRunning !== running()) loadProjects();
  if (wasRunning && !running()) {
    const st = d.job?.state;
    toast(st === "done" ? "成片完成 🎬" : st === "paused" ? "已暂停，等待你审阅" : st === "error" ? "运行出错" : "已停止", st === "error");
  }
}

function stageStates(pr, job) {
  const shots = pr.shots, chars = pr.characters;
  const all = (arr, f) => arr.length > 0 && arr.every(f);
  const inferred = {
    script: !!pr.style,
    storyboard: shots.length > 0,
    prompts: all(shots, (s) => s.video_prompt),
    portraits: all(chars, (c) => c.portrait),
    keyframes: all(shots, (s) => s.keyframe),
    animate: all(shots, (s) => s.video),
    review: all(shots, (s) => ["approved", "needs_review"].includes(s.status)),
    edit: !!pr.final_video,
  };
  const active = job && ["running", "queued"].includes(job.state) ? job.stage : null;
  return S.data.stages.map((st) => ({ st, cls: st === active ? "active" : inferred[st] ? "done" : job?.state === "paused" && job.stage === st ? "paused" : "" }));
}

function shotBusy(s, job) {
  if (!job || job.state !== "running") return false;
  if (job.stage === "keyframes") return !s.hashes.keyframe;
  if (job.stage === "animate") return !s.video || s.status === "keyframed";
  if (job.stage === "review") return s.status === "animated";
  return false;
}

function renderProject(animate = true) {
  const { project: pr, job } = S.data;
  const st = pr.style || {};
  const approved = pr.shots.filter((s) => s.status === "approved").length;
  const total = pr.shots.reduce((a, s) => a + s.duration_s, 0);
  const retries = pr.shots.reduce((a, s) => a + s.attempts, 0);
  const isRun = running();

  let banner = "";
  if (isRun) banner = `<div class="banner running"><span class="pulse"></span><div class="bt">${job.state === "queued" ? "排队中，等待上一个任务完成…" : `正在进行：<b>${STAGE_LB[job.stage] || "准备中"}</b>`}<small>多个模型共享统一内存，任务按阶段批量执行</small></div></div>`;
  else if (job?.state === "paused") banner = `<div class="banner paused"><div class="bt">已在「${STAGE_LB[job.stage]}」之后暂停。检查镜头，点开卡片可以修改动作和台词，满意后继续。</div><button class="btn primary" data-act="resume">${ICON.play}继续生成</button></div>`;
  else if (job?.state === "error") banner = `<div class="banner error"><div class="bt">运行出错，可修改后重试<small>${esc(job.error)}</small></div><button class="btn" data-act="resume">重试</button></div>`;
  else if (!pr.final_video && pr.style) banner = `<div class="banner paused"><div class="bt">这个项目还没有完成。</div><button class="btn primary" data-act="resume">${ICON.play}继续生成</button></div>`;

  const final = pr.final_video ? `
    <section class="final fade-in">
      <div class="player"><video controls playsinline src="${fileUrl(pr.final_video, pr.hashes.edit)}" poster="${fileUrl(pr.shots[0]?.keyframe, pr.shots[0]?.hashes.keyframe)}"></video></div>
      <div class="final-meta">
        <h3>成片</h3>
        <div class="stat-row">
          <div class="stat"><div class="v">${pr.shots.length}</div><div class="k">镜头</div></div>
          <div class="stat"><div class="v">${total.toFixed(0)}s</div><div class="k">时长</div></div>
          <div class="stat"><div class="v">${retries}</div><div class="k">自动重拍</div></div>
        </div>
        <ol class="beats">${pr.beats.map((b) => `<li>${esc(b)}</li>`).join("")}</ol>
        <a class="btn" href="${fileUrl(pr.final_video, pr.hashes.edit)}" download="${esc(st.title || "video")}.mp4">${ICON.dl}下载成片</a>
      </div>
    </section>` : "";

  $("#main").innerHTML = `
  <div class="wrap">
    <header class="p-head">
      <div>
        <div class="eyebrow"><b></b>${esc(CFG_LB[S.data.config] || S.data.config)} · ${esc(pr.id)}</div>
        <h1 class="p-title">${esc(st.title || "正在构思…")}</h1>
        <div class="p-idea">${esc(st.logline && st.logline !== st.title ? st.logline : pr.idea)}</div>
        <div class="tags">
          ${st.genre ? `<span class="tag hot">${esc(st.genre)}</span>` : ""}
          ${st.visual_style ? `<span class="tag">${esc(st.visual_style)}</span>` : ""}
          ${st.color_palette ? `<span class="tag">色调 · ${esc(st.color_palette)}</span>` : ""}
          ${pr.shots.length ? `<span class="tag">${approved}/${pr.shots.length} 镜通过</span>` : ""}
        </div>
      </div>
    </header>
    <div class="stepper">${stageStates(pr, job).map((x, i) => `
      <div class="step ${x.cls}"><div class="ic">${x.cls === "done" ? ICON.check : i + 1}</div><div class="lb">${STAGE_LB[x.st]}</div></div>`).join("")}
    </div>
    ${banner}
    ${final}
    <div class="tabs">
      <button class="tab ${S.tab === "shots" ? "on" : ""}" data-tab="shots">分镜<span class="n">${pr.shots.length}</span></button>
      <button class="tab ${S.tab === "cast" ? "on" : ""}" data-tab="cast">角色与场景<span class="n">${pr.characters.length}</span></button>
      <button class="tab ${S.tab === "log" ? "on" : ""}" data-tab="log">运行日志</button>
    </div>
    <section id="tabBody"></section>
  </div>`;

  document.querySelectorAll("[data-tab]").forEach((b) => (b.onclick = () => { S.tab = b.dataset.tab; renderProject(); }));
  document.querySelectorAll('[data-act="resume"]').forEach((b) => (b.onclick = resume));
  const body = $("#tabBody");
  if (S.tab === "shots") renderShots(body, pr, job);
  else if (S.tab === "cast") renderCast(body, pr);
  else renderLog(body);
  // live refreshes must not replay the entrance animation (it would keep cards half-transparent)
  if (!animate) document.querySelectorAll("#main .fade-in").forEach((e) => e.classList.remove("fade-in"));
}

function renderShots(el, pr, job) {
  if (!pr.shots.length) {
    el.innerHTML = `<div class="grid">${[0, 1, 2].map(() => `<div class="shot"><div class="media"><div class="ph">${running() ? "分镜师正在拆解镜头…" : "暂无镜头"}</div></div><div class="shot-body"><div class="action">&nbsp;</div></div></div>`).join("")}</div>`;
    return;
  }
  el.innerHTML = `<div class="grid">${pr.shots.map((s) => {
    const busy = shotBusy(s, job);
    const kf = fileUrl(s.keyframe, s.hashes.keyframe);
    const media = s.video
      ? `<video muted loop playsinline preload="metadata" poster="${kf}" src="${fileUrl(s.video, s.hashes.video)}"></video><span class="play"></span>`
      : s.keyframe ? `<img src="${kf}" alt="">`
      : `<div class="ph ${running() ? "" : "idle"}">${running() ? "等待生成" : "未生成"}</div>`;
    const score = s.score ?? null;
    const ringC = score == null ? "" : score >= 7 ? "var(--ok)" : score >= 5 ? "var(--warn)" : "var(--err)";
    const avatars = s.character_ids.map((cid) => pr.characters.find((c) => c.id === cid)).filter(Boolean)
      .map((c) => (c.portrait ? `<img title="${esc(c.name)}" src="${fileUrl(c.portrait, c.hashes.portrait)}">` : `<i title="${esc(c.name)}"></i>`)).join("");
    return `
    <article class="shot fade-in" data-shot="${s.id}">
      <div class="media">${media}<span class="sid">${s.id.toUpperCase()}</span><span class="dur">${s.duration_s}s</span>${busy ? '<div class="busy"><div class="spinner"></div></div>' : ""}</div>
      <div class="shot-body">
        <div class="shot-top"><span class="cam">${esc(s.shot_size)} · ${esc(s.camera)}</span><span class="badge ${s.status}">${STATUS_LB[s.status] || s.status}</span></div>
        <div class="action">${esc(s.action)}</div>
        ${s.dialogue ? `<div class="dialogue">“${esc(s.dialogue)}”</div>` : ""}
        <div class="shot-foot">
          ${score != null ? `<div class="ring" style="--v:${score * 10};--c:${ringC}"><span>${score.toFixed(1)}</span></div>` : ""}
          <span class="meta-s">${s.attempts ? `重拍 ${s.attempts} 次` : score != null ? "一次通过" : ""}</span>
          <div class="avatars">${avatars}</div>
        </div>
      </div>
    </article>`;
  }).join("")}</div>`;
  el.querySelectorAll(".shot").forEach((card) => {
    const v = card.querySelector("video");
    if (v) {
      card.onmouseenter = () => v.play().catch(() => {});
      card.onmouseleave = () => { v.pause(); v.currentTime = 0; };
    }
    card.onclick = () => openDrawer(card.dataset.shot);
  });
}

function renderCast(el, pr) {
  el.innerHTML = `
    <div class="cast">${pr.characters.map((c) => `
      <div class="char fade-in">
        <div class="portrait">${c.portrait ? `<img src="${fileUrl(c.portrait, c.hashes.portrait)}" alt="">` : ""}</div>
        <div class="cb">
          <h4>${esc(c.name)} <code>${esc(c.id)}</code></h4>
          <textarea data-char="${c.id}" ${running() ? "disabled" : ""}>${esc(c.appearance)}</textarea>
          <div><button class="btn" data-savechar="${c.id}" ${running() ? "disabled" : ""}>${ICON.save}保存并重做</button></div>
        </div>
      </div>`).join("") || '<div class="hint">剧本完成后会出现角色。</div>'}
    </div>
    ${pr.scenes.length ? `<div class="h-sec">场景</div><div class="scene-list">${pr.scenes.map((s) => `<div class="scene"><b>${esc(s.name)}</b>${esc(s.description)}</div>`).join("")}</div>` : ""}
    <div class="h-sec">外观描述会原样写进每个镜头的提示词里，是保持角色一致的关键。修改后只会重做包含该角色的镜头。</div>`;
  el.querySelectorAll("[data-savechar]").forEach((b) => (b.onclick = async () => {
    const cid = b.dataset.savechar;
    const appearance = el.querySelector(`[data-char="${cid}"]`).value;
    try {
      const r = await api(`/api/projects/${S.cur}/characters/${cid}`, { method: "PATCH", body: { appearance } });
      if (!r.changed.length) { toast("没有改动"); return; }
      await resume();
    } catch (e) { toast(e.message, true); }
  }));
}

async function renderLog(el) {
  el.innerHTML = '<div class="hint">加载中…</div>';
  let rows = [];
  try { rows = await api(`/api/projects/${S.cur}/trace`); } catch {}
  if (!rows.length) { el.innerHTML = '<div class="hint">暂无日志</div>'; return; }
  const t0 = rows[0].ts;
  const maxDur = Math.max(1, ...rows.map((r) => r.dur_ms || 0));
  const detail = (r) => [r.shot, r.id, r.backend, r.attempt ? `try ${r.attempt}` : "", r.cand != null ? `cand ${r.cand}` : "", r.cached ? "cache" : "", r.used_gb != null ? `${r.used_gb}GB` : ""].filter(Boolean).join(" · ");
  el.innerHTML = `<div class="log"><table>
    <tr><th>时间</th><th>类型</th><th>名称</th><th>详情</th><th style="width:22%">耗时</th><th></th></tr>
    ${rows.slice().reverse().map((r) => `<tr>
      <td>+${(r.ts - t0).toFixed(1)}s</td><td><span class="kind ${r.kind}">${r.kind}</span></td><td>${esc(r.name)}</td>
      <td>${esc(detail(r))}</td>
      <td>${r.dur_ms != null ? `<div style="display:flex;align-items:center;gap:8px"><div class="bar" style="width:${(r.dur_ms / maxDur) * 100}%"></div><span>${r.dur_ms}ms</span></div>` : ""}</td>
      <td>${r.ok === false ? `<span class="bad" title="${esc(r.error)}">✕</span>` : r.ok ? '<span class="okx">✓</span>' : ""}</td>
    </tr>`).join("")}
  </table></div>`;
}

/* ------------------------------------------------------------------ drawer */
function openDrawer(sid) {
  const pr = S.data.project;
  const s = pr.shots.find((x) => x.id === sid);
  if (!s) return;
  S.drawer = sid;
  const dis = running() ? "disabled" : "";
  const kf = fileUrl(s.keyframe, s.hashes.keyframe);
  $("#drawerInner").innerHTML = `
    <div class="d-media">${s.video ? `<video controls autoplay muted loop playsinline poster="${kf}" src="${fileUrl(s.video, s.hashes.video)}"></video>` : s.keyframe ? `<img src="${kf}">` : ""}
      <button class="d-close" id="dClose">${ICON.x}</button></div>
    <div class="d-body">
      <div class="d-title"><h3>镜头 ${s.id.toUpperCase()}</h3><span class="badge ${s.status}">${STATUS_LB[s.status]}</span>
        ${s.score != null ? `<span class="meta-s">评分 ${s.score.toFixed(1)}</span>` : ""}</div>
      <div class="row3">
        <div class="field"><label>景别</label><input name="shot_size" value="${esc(s.shot_size)}" ${dis}></div>
        <div class="field"><label>运镜</label><input name="camera" value="${esc(s.camera)}" ${dis}></div>
        <div class="field"><label>时长(秒)</label><input name="duration_s" type="number" min="1" max="10" step="0.5" value="${s.duration_s}" ${dis}></div>
      </div>
      <div class="field"><label>画面动作</label><textarea name="action" rows="3" ${dis}>${esc(s.action)}</textarea></div>
      <div class="field"><label>台词</label><input name="dialogue" value="${esc(s.dialogue)}" ${dis}></div>
      <div class="hint">改动作、景别、运镜或台词：会重新写提示词，然后重新生成这个镜头。直接改下面的提示词：跳过写提示词这一步。</div>
      <div class="field"><label>首帧提示词</label><textarea class="mono" name="image_prompt" rows="4" ${dis}>${esc(s.image_prompt)}</textarea></div>
      <div class="field"><label>视频提示词</label><textarea class="mono" name="video_prompt" rows="5" ${dis}>${esc(s.video_prompt)}</textarea></div>
      ${s.feedback.length ? `<div class="field"><label>质检记录</label><div class="feedback">${s.feedback.map((f) => `<div class="fb">${esc(f)}</div>`).join("")}</div></div>` : ""}
    </div>
    <div class="d-actions">
      <button class="btn primary" id="dSave" ${dis}>${ICON.save}保存并重新生成</button>
      <button class="btn" id="dReroll" ${dis} title="保持描述不变，换随机种子重抽关键帧和视频">${ICON.dice}换种子重抽</button>
      <div class="spacer"></div>
      <button class="btn ghost" id="dCancel">关闭</button>
    </div>`;
  $("#drawer").classList.add("on");
  $("#scrim").classList.add("on");
  $("#dClose").onclick = $("#dCancel").onclick = closeDrawer;
  $("#dSave").onclick = async () => {
    const body = {};
    $("#drawerInner").querySelectorAll("[name]").forEach((i) => (body[i.name] = i.name === "duration_s" ? parseFloat(i.value) : i.value));
    try {
      const r = await api(`/api/projects/${S.cur}/shots/${sid}`, { method: "PATCH", body });
      if (!r.changed.length) { toast("没有改动"); return; }
      closeDrawer();
      await resume(`已保存，只重做 ${sid.toUpperCase()}`);
    } catch (e) { toast(e.message, true); }
  };
  $("#dReroll").onclick = async () => {
    try { await api(`/api/projects/${S.cur}/shots/${sid}/reroll`, { method: "POST" }); closeDrawer(); toast(`正在重抽 ${sid.toUpperCase()}`); refresh(true); }
    catch (e) { toast(e.message, true); }
  };
}

function closeDrawer() {
  S.drawer = null;
  $("#drawer").classList.remove("on");
  $("#scrim").classList.remove("on");
  const v = $("#drawerInner video");
  if (v) v.pause();
}

async function resume(msg) {
  try {
    await api(`/api/projects/${S.cur}/resume`, { method: "POST", body: {} });
    toast(typeof msg === "string" ? msg : "继续生成");
    await refresh(true);
  } catch (e) { toast(e.message, true); }
}

/* ------------------------------------------------------------------ router */
function route() {
  closeDrawer();
  const h = location.hash;
  if (h.startsWith("#/p/")) openProject(h.slice(4)); else renderNew();
}
$("#btnNew").onclick = () => (location.hash = "#/new");
$("#scrim").onclick = closeDrawer;
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });
window.addEventListener("hashchange", route);
route();
