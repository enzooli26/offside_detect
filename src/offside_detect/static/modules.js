// Detection presets, weight availability and input locking.
import { $, api, message, show } from "./ui.js";
import { session } from "./state.js";
let model = { ready: false },
  poseModel = { ready: false };
export function selectedModules() {
  return {
    ...Object.fromEntries(
      Array.from(document.querySelectorAll("#modules input:checked"), (el) => [el.name, el.value]),
    ),
    tracking: $("tracking").value,
  };
}
function updateModules() {
  $("model-state").textContent = model.message || "正在检查本地模型…";
  show("download", !!model.download);
  $("pose-state").textContent = poseModel.message || "正在检查姿态模型…";
  show("pose-download", !!poseModel.download);
  $("weights").classList.toggle("ready", model.ready && poseModel.ready);
  $("pose-download").disabled = session.busy;
  $("modules").querySelector('input[value="pose"]').disabled = session.busy || !poseModel.ready;
  $("tracking").disabled = session.busy || !!model.outdated;
  $("enhance").disabled = session.busy || !model.ready || !poseModel.ready || !!model.outdated;
  for (const el of document.querySelectorAll(
    '#modules input[value="fusion"], #modules input[value="yolo"]',
  ))
    el.disabled = session.busy || !model.ready;
  $("modules").querySelector('input[value="refine"]').disabled = session.busy || !!model.outdated;
  $("download").disabled = session.busy;
  $("classic").disabled = session.busy;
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
export function lock(value) {
  session.busy = value;
  for (const el of document.querySelectorAll("#setup input,#setup select,#demo")) el.disabled = value;
  $("start").disabled = value || (!session.file && $("samples").value === "");
  updateModules();
  show("progress", value);
}

export function configureModels(state, pose) {
  poseModel = pose || { ready: false, message: "请重新双击启动文件以使用 V012。" };
  model = state || { ready: false, message: "请重新双击启动文件以使用新版检测模块。" };
  if (!state || !pose) model.outdated = true;
  updateModules();
}
