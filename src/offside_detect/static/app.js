"use strict";
const $ = (id) => document.getElementById(id);
const labels = {
  onside: "未发现越位位置",
  offside_receiver: "越位接球候选",
  ground_onside: "脚点未越位",
  offside_interference: "干扰待复核",
  potential_interference: "疑似干扰",
  position_uncertain: "接近位置线",
  insufficient_defensive_visibility: "防线不完整",
  insufficient_ball_position: "球位置不足",
  calibration_uncertain: "标定待复核",
  contact_uncertain: "触球待复核",
  direction_uncertain: "方向待复核",
  estimate_ahead: "疑似越线",
  estimate_behind: "预计在线后",
  estimate_close: "接近位置线",
  review_required: "候选待复核",
  half_uncertain: "半场待确认",
  offside_position_candidate: "越位位置候选",
};
const names = [
  "接球人 A",
  "防守参考点 D",
  "球 B",
  "场线 1 · 起点",
  "场线 1 · 终点",
  "场线 2 · 起点",
  "场线 2 · 终点",
];
const bones = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [5, 11],
  [6, 12],
  [11, 12],
  [11, 13],
  [12, 14],
  [13, 15],
  [14, 16],
];
const parts = { foot: "脚点", head: "头部", shoulder: "肩", hip: "髋", knee: "膝", ankle: "踝" };
const drafts = new Map();
const loupe = $("loupe"),
  zoom = loupe.getContext("2d");
const canvas = $("picture"),
  context = canvas.getContext("2d");
let job,
  result,
  file,
  url,
  image,
  frame = 0,
  active = 0,
  dots = [],
  estimate,
  original = false;
let busy = false,
  editing = false,
  visible = true,
  requestId = 0,
  timer,
  debounce,
  loaded = false,
  saving = false;
const broadcast = () => result?.mode === "broadcast_review";
const files = () => "/files/" + job + "/";
const at = () => result?.events.find((e) => e.frame === frame);
const reviewed = () => result?.reviews?.find((e) => e.frame === frame);
const time = (seconds) =>
  String(Math.floor(seconds / 60)).padStart(2, "0") + ":" + (seconds % 60).toFixed(2).padStart(5, "0");
function message(text = "", error = false) {
  $("feedback").textContent = text;
  $("feedback").classList.toggle("error", error);
}
async function api(path, body) {
  const resp = await fetch(path, body === undefined ? {} : { method: "POST", body });
  const data = await resp.json();
  if (!resp.ok) throw Error(data.error || "请求失败");
  return data;
}
function show(id, yes = true) {
  $(id).toggleAttribute("hidden", !yes);
}
function stage(id, caption) {
  for (const key of ["picture", "pitch", "local"]) show(key, key === id);
  $("caption").textContent = caption || "";
  show("caption", !!caption);
}
async function load(src, caption) {
  const token = ++requestId;
  loupe.hidden = true;
  loaded = false;
  const incoming = new Image();
  incoming.src = src;
  try {
    await incoming.decode();
  } catch {
    if (token === requestId) message("画面无法加载，请尝试另一帧。", true);
    return;
  }
  if (token !== requestId) return;
  image = incoming;
  loaded = true;
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  stage("picture", caption);
  draw();
}
function draw() {
  if (!image || !loaded) return;
  context.drawImage(image, 0, 0);
  if (!broadcast() || !visible) return;
  const [w, h] = result.review_size;
  context.save();
  context.scale(canvas.width / w, canvas.height / h);
  function line(a, b, color, dashed = false) {
    if (!a || !b) return;
    context.beginPath();
    context.moveTo(...a);
    context.lineTo(...b);
    context.strokeStyle = color;
    context.setLineDash(dashed ? [6, 4] : []);
    context.lineWidth = 1.8;
    context.stroke();
    context.setLineDash([]);
  }
  if (!editing && !reviewed()) {
    const players = at()?.evidence.players || [];
    const frameTracks = result.tracking?.frames[frame] || [];
    if (!players.length) {
      context.strokeStyle = "#a6eac277";
      context.lineWidth = 0.8;
      for (const [, x, y, u, v] of frameTracks) context.strokeRect(x, y, u - x, v - y);
    }
    for (const p of players) {
      if (p.keypoints) {
        for (const [a, b] of bones) {
          const start = p.keypoints[a],
            end = p.keypoints[b];
          if (start && end) line(start.slice(0, 2), end.slice(0, 2), "#effff4c9");
        }
        for (const joint of p.keypoints)
          if (joint) {
            context.fillStyle = "#edffb4";
            context.fillRect(joint[0] - 0.75, joint[1] - 0.75, 1.5, 1.5);
          }
        if (p.part_pixel && p.part !== "foot") line(p.part_pixel, p.position_point, "#ffbd63", true);
      }
      context.beginPath();
      if (p.box) {
        const [x, y, u, v] = p.box;
        context.strokeStyle = ["#50c7ffa8", "#ffc27ca8"][p.team] || "#ffffff75";
        context.lineWidth = 0.9;
        context.strokeRect(x, y, u - x, v - y);
      }
      context.arc(...p.foot, 2.7, 0, Math.PI * 2);
      context.fillStyle = ["#50c7ff", "#ffc27c"][p.team] || "#ddd";
      context.fill();
    }
    context.font = "bold 9px Consolas, monospace";
    context.fillStyle = "#caffdb";
    context.strokeStyle = "#0b1b16";
    context.lineWidth = 2.2;
    for (const [id, x, y] of frameTracks) {
      context.strokeText(String(id), x, Math.max(y - 1, 10));
      context.fillText(String(id), x, Math.max(y - 1, 10));
    }
  }
  if (estimate) line(...estimate.line, "#c0ff61");
  line(dots[3], dots[4], "#eef4ec", true);
  line(dots[5], dots[6], "#eef4ec", true);
  dots.forEach((p, i) => {
    if (!p) return;
    context.beginPath();
    context.arc(...p, i < 3 ? 5 : 3, 0, Math.PI * 2);
    context.fillStyle = ["#ff9857", "#43c6ff", "#fff"][i] || "#edf2ae";
    context.strokeStyle = "#14202c";
    context.lineWidth = 1.4;
    context.fill();
    context.stroke();
    if (i < 3) {
      context.font = "bold 11px Arial";
      context.lineWidth = 2.8;
      const text = ["A", "D", "B"][i],
        x = p[0] > w - 20 ? p[0] - 14 : p[0] + 7,
        y = p[1] < 12 ? p[1] + 14 : p[1] - 5;
      context.strokeText(text, x, y);
      context.fillText(text, x, y);
    }
  });
  context.restore();
}
function pointButtons() {
  $("points").replaceChildren(
    ...names.map((name, i) => {
      const b = document.createElement("button");
      b.textContent = name;
      b.classList.toggle("done", !!dots[i]);
      b.classList.toggle("active", active === i);
      b.onclick = () => {
        active = i;
        pointButtons();
      };
      return b;
    }),
  );
}
function edit() {
  drafts.set(frame, { dots, active, half: $("half").value, direction: $("direction").value });
  estimate = null;
  editing = true;
  visible = true;
  $("toggle").textContent = "隐藏标记";
  $("verdict").textContent = "正在标记";
  message("当前帧有未保存的标记。");
  $("margin").textContent = "";
  $("reason").textContent = "确认触球、半场及防线。保存时按该帧的标记重新计算。";
  pointButtons();
  draw();
}
function pointer(e) {
  if (!broadcast() || !loaded || saving) return;
  const box = canvas.getBoundingClientRect();
  const scale = Math.min(box.width / canvas.width, box.height / canvas.height);
  const x = (e.clientX - box.left - box.width / 2) / scale / canvas.width + 0.5;
  const y = (e.clientY - box.top - box.height / 2) / scale / canvas.height + 0.5;
  if (x < 0 || x >= 1 || y < 0 || y >= 1) return;
  return [x, y, scale];
}
canvas.onpointerleave = () => {
  loupe.hidden = true;
};
canvas.onpointermove = (e) => {
  const point = pointer(e);
  if (!point || e.pointerType !== "mouse") {
    loupe.hidden = true;
    return;
  }
  const [x, y, scale] = point;
  loupe.hidden = false;
  loupe.classList.toggle("left", x > 0.55);
  const side = 48 / scale;
  zoom.fillStyle = "#101618";
  zoom.fillRect(0, 0, 144, 144);
  zoom.drawImage(
    image,
    x * canvas.width - side / 2,
    y * canvas.height - side / 2,
    side,
    side,
    0,
    0,
    144,
    144,
  );
  zoom.beginPath();
  zoom.moveTo(61, 72);
  zoom.lineTo(83, 72);
  zoom.moveTo(72, 61);
  zoom.lineTo(72, 83);
  zoom.strokeStyle = "#0009";
  zoom.lineWidth = 3;
  zoom.stroke();
  zoom.strokeStyle = "#c0ff61";
  zoom.lineWidth = 1;
  zoom.stroke();
};
canvas.onclick = (e) => {
  const point = pointer(e);
  if (!point) return;
  const [x, y] = point;
  dots[active] = [x * result.review_size[0], y * result.review_size[1]].map((v) => Math.floor(v * 10) / 10);
  active = (active + 1) % 7;
  edit();
};
$("half").onchange = $("direction").onchange = edit;
$("clear").onclick = () => {
  dots = [];
  active = 0;
  edit();
};
$("toggle").onclick = () => {
  visible = !visible;
  $("toggle").textContent = visible ? "隐藏标记" : "显示标记";
  draw();
};
$("png").onclick = () => {
  if (!loaded) return;
  const link = document.createElement("a");
  link.download = "review-" + frame + ".png";
  link.href = canvas.toDataURL();
  link.click();
};
$("save").onclick = async () => {
  if (!loaded || saving) return;
  if (![0, 1, 2, 3, 4].every((i) => dots[i]) || !!dots[5] !== !!dots[6]) {
    message("请补齐三处位置和每条参考线的两个端点。", true);
    return;
  }
  const data = {
    frame,
    direction: $("direction").value,
    half: $("half").value,
    attacker: dots[0],
    defender: dots[1],
    ball: dots[2],
    reference: [...dots[3], ...dots[4]],
    second: dots[5] ? [...dots[5], ...dots[6]] : null,
  };
  try {
    saving = true;
    result = await api("/api/jobs/" + job + "/review", JSON.stringify(data));
    drafts.delete(data.frame);
    saving = false;
    seek(data.frame);
    message("复核已保存到 JSON。可单独保存划线画面。");
  } catch (error) {
    message(error.message, true);
  } finally {
    saving = false;
  }
};
function list() {
  const rows = [
    ...result.events.filter((e) => !result.reviews?.some((r) => r.frame === e.frame)),
    ...(result.reviews || []),
  ].sort((a, b) => a.frame - b.frame);
  $("count").textContent =
    result.events.length + " 个自动或导入事件 · " + (result.reviews || []).length + " 次复核";
  $("events-list").replaceChildren(
    ...rows.map((item) => {
      const button = document.createElement("button"),
        tag = document.createElement("small");
      tag.textContent = time(item.time_seconds) + "  /  F" + item.frame;
      button.append(tag, (item.method ? "已复核 · " : "") + (labels[item.status] || "待复核"));
      button.classList.toggle("active", item.frame === frame);
      button.onclick = () => seek(item.frame);
      return button;
    }),
  );
  if (!rows.length) $("events-list").textContent = result.message;
}
function seek(index) {
  if (!result || saving) return;
  clearTimeout(debounce);
  frame = Math.min(result.frames_read - 1, Math.max(0, index));
  editing = false;
  visible = true;
  original = false;
  $("seek").value = frame;
  $("toggle").textContent = "隐藏标记";
  $("clock").textContent = time(frame / result.fps);
  $("frame-label").textContent = "F " + frame + " / " + (result.frames_read - 1);
  const event = at(),
    review = reviewed(),
    evidence = event?.evidence;
  const timing = event?.timing;
  $("timing").textContent =
    timing?.status === "refined"
      ? "精检 F" +
        timing.coarse_frame +
        " → F" +
        event.frame +
        " · " +
        (timing.ball_source === "observed" ? "观测球点" : "轨迹推算球点")
      : timing?.status === "fallback"
        ? "精检证据不足 · 保留 F" + event.frame
        : timing?.status === "skipped"
          ? "静止回放 · 跳过精检"
          : "";
  $("caption").hidden = true;
  estimate = review?.measurement || evidence?.estimate;
  const geometry = evidence?.geometry;
  $("geometry").textContent = review
    ? ""
    : geometry
      ? (geometry.vanishing ? "消失点投影" : "多线近似平行") +
        " · " +
        geometry.inliers +
        " 条场线" +
        (geometry.source === "neighbor" ? " · 借用 F" + geometry.neighbor_frame : "")
      : evidence?.geometry_status === "insufficient_lines"
        ? "场线不足 · 待人工标线"
        : "";
  const details = [];
  if (!review && evidence?.pose) {
    details.push("姿态 " + evidence.pose.located + "/" + evidence.pose.players + " 人");
    if (estimate)
      details.push("A " + parts[estimate.attacker_part] + " / D " + parts[estimate.defender_part]);
  }
  if (result.tracking) details.push("跟踪 " + result.tracking.frames[frame].length + " 人");
  $("body-detail").textContent = details.join(" · ");
  $("verdict").textContent = labels[review?.status || event?.status] || "逐帧复核";
  $("reason").textContent = review
    ? "人工标记 · " +
      (estimate.projection === "vanishing_point" ? "双线透视" : "平行近似") +
      " · 界限由" +
      (estimate.boundary === "ball" ? "球" : "对手") +
      "决定。脚点结果仅供复核。"
    : event?.message || (broadcast() ? "当前帧没有候选。可直接在画面中补标。" : result.message);
  if (review && event)
    $("reason").textContent += " 原自动提示为「" + (labels[event.status] || "待复核") + "」。";
  $("margin").textContent = estimate
    ? (estimate.margin_px > 0 ? "+" : "") + estimate.margin_px.toFixed(1) + " px"
    : "";
  $("direction").value = estimate?.direction || evidence?.direction || "right";
  $("half").value = review?.half || "unknown";
  dots = estimate
    ? [
        estimate.attacker,
        estimate.defender,
        estimate.ball,
        estimate.reference.slice(0, 2),
        estimate.reference.slice(2),
      ]
    : [null, null, evidence?.ball];
  if (!estimate && geometry)
    dots.push(...geometry.references.flatMap((ref) => [ref.slice(0, 2), ref.slice(2)]));
  if (estimate?.second) dots.push(estimate.second.slice(0, 2), estimate.second.slice(2));
  active = 0;
  pointButtons();
  list();
  message();
  const draft = drafts.get(frame);
  if (draft) {
    dots = draft.dots;
    active = draft.active;
    $("direction").value = draft.direction;
    $("half").value = draft.half;
    edit();
    message("已恢复该帧的未保存标记。");
  }
  show("original", !!event && !broadcast());
  $("original").textContent = "查看原始帧";
  if (broadcast())
    load(
      "/api/jobs/" + job + "/frames/" + frame,
      review ? "人工复核" : event ? "自动候选 · 待确认" : "原始画面",
    );
  else
    load(
      files() + (event?.preview || result.preview),
      result.output_view === "source_review" ? "原画面复核" : "鸟瞰分析",
    );
}
$("original").onclick = () => {
  original = !original;
  load(files() + (original ? at().source : at().preview), original ? "原始帧" : "分析帧");
  $("original").textContent = original ? "查看分析帧" : "查看原始帧";
};
$("seek").oninput = () => {
  if (saving) return;
  loaded = false;
  requestId++;
  clearTimeout(debounce);
  debounce = setTimeout(() => seek(Number($("seek").value)), 85);
};
$("prev").onclick = () => seek(frame - 1);
$("next").onclick = () => seek(frame + 1);
document.onkeydown = (e) => {
  if (!broadcast() || $("guide").open || ["SELECT", "INPUT"].includes(e.target.tagName)) return;
  if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    seek(frame + (e.key === "ArrowRight" ? 1 : -1));
  }
};
function complete(data) {
  result = data;
  busy = false;
  show("setup", false);
  show("sourcebar", false);
  for (const id of ["downloads", "strip", "result"]) show(id);
  show("transport", broadcast());
  show("tools", broadcast());
  show("methods", !!result.modules);
  if (result.modules) {
    $("config").textContent = ["ball", "players", "timing", "body", "tracking"]
      .map((name) => {
        if (name === "tracking")
          return $("tracking").querySelector(`option[value="${result.modules[name]}"]`).textContent;
        const label = document.querySelector(
          `#modules input[name="${name}"][value="${result.modules[name]}"]`,
        ).parentElement;
        return label.textContent.trim();
      })
      .join("  ·  ");
  }
  canvas.classList.toggle("edit", broadcast());
  $("local").pause();
  $("summary").textContent =
    result.frames_read +
    " 帧 · " +
    result.fps.toFixed(2) +
    " fps" +
    (result.total_seconds ? " · 用时 " + result.total_seconds.toFixed(2) + " 秒" : "") +
    " · " +
    (result.message || "标注分析完成");
  $("movie").href = files() + "analysis.mp4";
  $("report").href = files() + "report.json";
  $("seek").max = result.frames_read - 1;
  seek(result.events[0]?.frame || 0);
}
let model = { ready: false },
  poseModel = { ready: false };
function selectedModules() {
  return {
    ...Object.fromEntries(
      Array.from(document.querySelectorAll("#modules input:checked"), (el) => [el.name, el.value]),
    ),
    tracking: $("tracking").value,
  };
}
function updateModules() {
  show("modules", $("mode").value === "broadcast");
  $("model-state").textContent = model.message || "正在检查本地模型…";
  show("download", !!model.download);
  $("pose-state").textContent = poseModel.message || "正在检查姿态模型…";
  show("pose-download", !!poseModel.download);
  $("weights").classList.toggle("ready", model.ready && poseModel.ready);
  $("pose-download").disabled = busy;
  $("modules").querySelector('input[value="pose"]').disabled = busy || !poseModel.ready;
  $("tracking").disabled = busy || !!model.outdated;
  $("enhance").disabled = busy || !model.ready || !poseModel.ready || !!model.outdated;
  for (const el of document.querySelectorAll(
    '#modules input[value="fusion"], #modules input[value="yolo"]',
  ))
    el.disabled = busy || !model.ready;
  $("modules").querySelector('input[value="refine"]').disabled = busy || !!model.outdated;
  $("download").disabled = busy;
  $("classic").disabled = busy;
  if ($("mode").value === "broadcast") {
    const config = selectedModules();
    $("hint").textContent =
      config.tracking !== "classic"
        ? "全片逐帧跟踪，切镜后重新编号。处理较慢，建议使用短片。"
        : config.body === "pose"
          ? "姿态只在候选帧估计。关键点不足时沿用脚点，手臂不参与比较。"
          : config.ball === "fusion" || config.players === "yolo"
            ? "本机 CPU 推理耗时较长。两项 YOLO 检测共用模型，结果仍需人工复核。"
            : config.timing === "refine"
              ? "按原帧率追踪球与脚点，证据不足时保留粗定位帧。"
              : "使用可见球场线和脚点估计位置。触球、遮挡与实际参与比赛仍需人工确认。";
  } else
    $("hint").textContent =
      $("mode").value === "fixed" ? "请使用边界与中线清晰的固定全景视频。" : "请同时提供标定和事件 JSON。";
}
$("modules").onchange = updateModules;
for (const preset of ["classic", "enhance"]) {
  $(preset).onclick = () => {
    $("tracking").value = preset === "classic" ? "classic" : "bytetrack";
    for (const el of document.querySelectorAll("#modules input"))
      if ((el.value === "classic") === (preset === "classic")) el.checked = true;
    updateModules();
  };
}
async function installModel(pose) {
  lock(true);
  show("progress", false);
  message("正在下载并校验" + (pose ? "姿态" : "检测") + "模型…");
  try {
    const state = await api(pose ? "/api/pose-model" : "/api/model", "");
    if (pose) poseModel = state;
    else model = state;
    message(state.message, !state.ready);
  } catch (error) {
    message(error.message, true);
  } finally {
    lock(false);
  }
}
$("download").onclick = () => installModel(false);
$("pose-download").onclick = () => installModel(true);
function lock(value) {
  busy = value;
  for (const el of document.querySelectorAll("#setup input,#setup select,#demo")) el.disabled = value;
  $("mode").disabled = value || (!file && $("samples").value !== "");
  $("start").disabled = value || (!file && $("samples").value === "");
  updateModules();
  show("progress", value);
}
function fail(e) {
  lock(false);
  localStorage.removeItem("jobV12");
  message(e.message, true);
}
async function poll() {
  try {
    const state = await api("/api/jobs/" + job);
    $("progress").value = state.progress;
    if (state.status === "complete") {
      complete(state.result);
      return;
    }
    if (state.status === "failed") throw Error(state.message);
    message(state.message + " · " + state.progress + "%");
    timer = setTimeout(poll, 500);
  } catch (e) {
    fail(e);
  }
}
async function start(demo) {
  if (busy) return;
  lock(true);
  message("正在准备素材…");
  try {
    if (demo || !file) {
      const path = demo ? "/api/demo" : "/api/samples/" + $("samples").value;
      job = (await api(path, demo ? "" : JSON.stringify({ modules: selectedModules() }))).id;
    } else {
      const mode = $("mode").value;
      const kinds = mode === "manual" ? ["video", "calibration", "events"] : ["video"];
      if (kinds.slice(1).some((k) => !$(k).files[0])) throw Error("请同时提供标定和事件 JSON。");
      job = (await api("/api/jobs", "")).id;
      const base = "/api/jobs/" + job + "/";
      for (const kind of kinds) await api(base + kind, kind === "video" ? file : $(kind).files[0]);
      await api(
        base + "start",
        JSON.stringify({
          mode: mode === "broadcast" ? mode : "fixed",
          modules: mode === "broadcast" ? selectedModules() : undefined,
          threshold: Number($("threshold").value),
        }),
      );
    }
    localStorage.setItem("jobV12", job);
    poll();
  } catch (error) {
    fail(error);
  }
}
$("start").onclick = () => start(false);
$("demo").onclick = () => start(true);
$("mode").onchange = () => {
  show("annotations", $("mode").value === "manual");
  updateModules();
};
function choose(f) {
  if (!f || busy) return;
  file = f;
  requestId++;
  $("samples").value = "";
  $("mode").disabled = false;
  if (url) URL.revokeObjectURL(url);
  $("filename").textContent = $("source-name").textContent = file.name;
  const video = $("local");
  video.src = url = URL.createObjectURL(file);
  video.onerror = () => {
    if (result || !file) return;
    stage("pitch", "球场示意");
    message("浏览器无法预览此编码，仍可尝试分析。");
  };
  stage("local");
  lock(false);
  message();
}
$("video").onchange = () => choose($("video").files[0]);
$("drop").ondragover = (e) => {
  e.preventDefault();
  $("drop").classList.add("drag");
};
$("drop").ondragleave = () => $("drop").classList.remove("drag");
$("drop").ondrop = (e) => {
  e.preventDefault();
  $("drop").classList.remove("drag");
  choose(e.dataTransfer.files[0]);
};
function sample() {
  const id = $("samples").value;
  file = null;
  $("video").value = "";
  $("local").pause();
  $("filename").textContent = "点击选择或拖入视频";
  $("source-name").textContent = id === "" ? "等待导入" : $("samples").selectedOptions[0].text;
  $("mode").value = "broadcast";
  $("mode").onchange();
  lock(false);
  $("mode").disabled = id !== "";
  message();
  if (id === "") {
    requestId++;
    stage("pitch", "球场示意");
  } else load("/api/samples/" + id + ".jpg", "本机样本 · 首帧");
}
$("samples").onchange = sample;
$("help").onclick = () => $("guide").showModal();
$("reset").onclick = () => {
  if (drafts.size && !confirm("新建分析会放弃未保存的标记，继续吗？")) return;
  localStorage.removeItem("jobV12");
  location.reload();
};
$("stop").onclick = async () => {
  if (!confirm("关闭本机工作台？再次双击启动文件可重新打开。")) return;
  clearTimeout(timer);
  await api("/api/shutdown", "");
  localStorage.removeItem("jobV12");
  document.body.replaceChildren();
  const note = document.createElement("main");
  note.className = "wrap intro";
  note.textContent = "工作台已关闭。";
  document.body.append(note);
};
async function init() {
  job = localStorage.getItem("jobV12");
  const { samples, model: state, pose } = await api("/api/samples");
  poseModel = pose || { ready: false, message: "请重新双击启动文件以使用 V012。" };
  model = state || { ready: false, message: "请重新双击启动文件以使用新版检测模块。" };
  if (!state || !pose) model.outdated = true;
  updateModules();
  $("samples").add(new Option("自行导入视频", ""));
  samples.forEach((name, i) => $("samples").add(new Option(name, String(i))));
  show("sample-box", !!samples.length);
  if (samples.length) {
    $("samples").value = String(Math.min(3, samples.length - 1));
    sample();
  }
  if (job) {
    lock(true);
    poll();
  }
}
init().catch(fail);
