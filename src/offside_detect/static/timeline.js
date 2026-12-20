// Navigate events and render the review panel for the selected frame.
import { $, show, message } from "./ui.js";
import { session, view, at, reviewed, broadcast, drafts, files } from "./state.js";
import { canvas, load } from "./canvas.js";
import { pointButtons, edit } from "./review.js";
let debounce;
let original = false;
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
const parts = { foot: "脚点", head: "头部", shoulder: "肩", hip: "髋", knee: "膝", ankle: "踝" };
const time = (seconds) =>
  String(Math.floor(seconds / 60)).padStart(2, "0") + ":" + (seconds % 60).toFixed(2).padStart(5, "0");
function list() {
  const rows = [
    ...session.result.events.filter((e) => !session.result.reviews?.some((r) => r.frame === e.frame)),
    ...(session.result.reviews || []),
  ].sort((a, b) => a.frame - b.frame);
  $("count").textContent =
    session.result.events.length +
    " 个自动或导入事件 · " +
    (session.result.reviews || []).length +
    " 次复核";
  $("events-list").replaceChildren(
    ...rows.map((item) => {
      const button = document.createElement("button"),
        tag = document.createElement("small");
      tag.textContent = time(item.time_seconds) + "  /  F" + item.frame;
      button.append(tag, (item.method ? "已复核 · " : "") + (labels[item.status] || "待复核"));
      button.classList.toggle("active", item.frame === view.frame);
      button.onclick = () => seek(item.frame);
      return button;
    }),
  );
  if (!rows.length) $("events-list").textContent = session.result.message;
}

function showEvidence(event, review) {
  const evidence = event?.evidence;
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
  view.estimate = review?.measurement || evidence?.estimate;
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
    if (view.estimate)
      details.push(
        "A " + parts[view.estimate.attacker_part] + " / D " + parts[view.estimate.defender_part],
      );
  }
  if (session.result.tracking)
    details.push("跟踪 " + session.result.tracking.frames[view.frame].length + " 人");
  $("body-detail").textContent = details.join(" · ");
  $("verdict").textContent = labels[review?.status || event?.status] || "逐帧复核";
  $("reason").textContent = review
    ? "人工标记 · " +
      (view.estimate.projection === "vanishing_point" ? "双线透视" : "平行近似") +
      " · 界限由" +
      (view.estimate.boundary === "ball" ? "球" : "对手") +
      "决定。脚点结果仅供复核。"
    : event?.message || (broadcast() ? "当前帧没有候选。可直接在画面中补标。" : session.result.message);
  if (review && event)
    $("reason").textContent += " 原自动提示为「" + (labels[event.status] || "待复核") + "」。";
  $("margin").textContent = view.estimate
    ? (view.estimate.margin_px > 0 ? "+" : "") + view.estimate.margin_px.toFixed(1) + " px"
    : "";
  $("direction").value = view.estimate?.direction || evidence?.direction || "right";
  $("half").value = review?.half || "unknown";
}
function restorePoints(evidence) {
  const geometry = evidence?.geometry;
  view.dots = view.estimate
    ? [
        view.estimate.attacker,
        view.estimate.defender,
        view.estimate.ball,
        view.estimate.reference.slice(0, 2),
        view.estimate.reference.slice(2),
      ]
    : [null, null, evidence?.ball];
  if (!view.estimate && geometry)
    view.dots.push(...geometry.references.flatMap((ref) => [ref.slice(0, 2), ref.slice(2)]));
  if (view.estimate?.second)
    view.dots.push(view.estimate.second.slice(0, 2), view.estimate.second.slice(2));
  view.active = 0;
  pointButtons();
  list();
  message();
  const draft = drafts.get(view.frame);
  if (draft) {
    view.dots = draft.dots;
    view.active = draft.active;
    $("direction").value = draft.direction;
    $("half").value = draft.half;
    edit();
    message("已恢复该帧的未保存标记。");
  }
}
export function seek(index) {
  if (!session.result || view.saving) return;
  clearTimeout(debounce);
  view.frame = Math.min(session.result.frames_read - 1, Math.max(0, index));
  view.editing = false;
  view.visible = true;
  original = false;
  $("seek").value = view.frame;
  $("toggle").textContent = "隐藏标记";
  $("clock").textContent = time(view.frame / session.result.fps);
  $("frame-label").textContent = "F " + view.frame + " / " + (session.result.frames_read - 1);
  const event = at(),
    review = reviewed(),
    evidence = event?.evidence;

  showEvidence(event, review);
  restorePoints(evidence);
  show("original", !!event && !broadcast());
  $("original").textContent = "查看原始帧";
  if (broadcast())
    load(
      "/api/jobs/" + session.job + "/frames/" + view.frame,
      review ? "人工复核" : event ? "自动候选 · 待确认" : "原始画面",
    );
  else
    load(
      files() + (event?.preview || session.result.preview),
      session.result.output_view === "source_review" ? "原画面复核" : "鸟瞰分析",
    );
}
$("original").onclick = () => {
  original = !original;
  load(files() + (original ? at().source : at().preview), original ? "原始帧" : "分析帧");
  $("original").textContent = original ? "查看分析帧" : "查看原始帧";
};
$("seek").oninput = () => {
  if (view.saving) return;
  view.loaded = false;
  view.requestId++;
  clearTimeout(debounce);
  debounce = setTimeout(() => seek(Number($("seek").value)), 85);
};
$("prev").onclick = () => seek(view.frame - 1);
$("next").onclick = () => seek(view.frame + 1);
document.onkeydown = (e) => {
  if (!broadcast() || $("guide").open || ["SELECT", "INPUT"].includes(e.target.tagName)) return;
  if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    seek(view.frame + (e.key === "ArrowRight" ? 1 : -1));
  }
};
export function complete(data) {
  session.result = data;
  session.busy = false;
  show("setup", false);
  show("sourcebar", false);
  for (const id of ["downloads", "strip", "result"]) show(id);
  show("transport", broadcast());
  show("tools", broadcast());
  show("methods", !!session.result.modules);
  if (session.result.modules) {
    $("config").textContent = ["ball", "players", "timing", "body", "tracking"]
      .map((name) => {
        if (name === "tracking")
          return $("tracking").querySelector(`option[value="${session.result.modules[name]}"]`)
            .textContent;
        const label = document.querySelector(
          `#modules input[name="${name}"][value="${session.result.modules[name]}"]`,
        ).parentElement;
        return label.textContent.trim();
      })
      .join("  ·  ");
  }
  canvas.classList.toggle("edit", broadcast());
  $("local").pause();
  $("summary").textContent =
    session.result.frames_read +
    " 帧 · " +
    session.result.fps.toFixed(2) +
    " fps" +
    (session.result.total_seconds ? " · 用时 " + session.result.total_seconds.toFixed(2) + " 秒" : "") +
    " · " +
    (session.result.message || "标注分析完成");
  $("movie").href = files() + "analysis.mp4";
  $("report").href = files() + "report.json";
  $("seek").max = session.result.frames_read - 1;
  seek(session.result.events[0]?.frame || 0);
}
