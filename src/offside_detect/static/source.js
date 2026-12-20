// Local uploads and sample previews.
import { $, message, stage } from "./ui.js";
import { session, view } from "./state.js";
import { load } from "./canvas.js";
import { lock } from "./modules.js";
let url;
function choose(f) {
  if (!f || session.busy) return;
  session.file = f;
  view.requestId++;
  $("samples").value = "";
  if (url) URL.revokeObjectURL(url);
  $("filename").textContent = $("source-name").textContent = session.file.name;
  const video = $("local");
  video.src = url = URL.createObjectURL(session.file);
  video.onerror = () => {
    if (session.result || !session.file) return;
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
export function sample() {
  const id = $("samples").value;
  session.file = null;
  $("video").value = "";
  $("local").pause();
  $("filename").textContent = "点击选择或拖入视频";
  $("source-name").textContent = $("samples").selectedOptions[0].text;
  lock(false);
  message();
  load("/api/samples/" + id + ".jpg", "本机样本 · 首帧");
}
$("samples").onchange = sample;
