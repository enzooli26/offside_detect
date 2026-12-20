// Page entry point: restore the last job or start a new analysis.
import { $, api, message, show } from "./ui.js";
import { session, drafts } from "./state.js";
import { bindReview } from "./review.js";
import { complete, seek } from "./timeline.js";
import { configureModels, lock, selectedModules } from "./modules.js";
import { sample } from "./source.js";

let timer;
bindReview(seek);
function fail(e) {
  lock(false);
  localStorage.removeItem("jobV12");
  message(e.message, true);
}
async function poll() {
  try {
    const state = await api("/api/jobs/" + session.job);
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
  if (session.busy) return;
  lock(true);
  message("正在准备素材…");
  try {
    if (demo || !session.file) {
      const path = demo ? "/api/demo" : "/api/samples/" + $("samples").value;
      session.job = (await api(path, demo ? "" : JSON.stringify({ modules: selectedModules() }))).id;
    } else {
      session.job = (await api("/api/jobs", "")).id;
      const base = "/api/jobs/" + session.job + "/";
      await api(base + "video", session.file);
      await api(base + "start", JSON.stringify({ mode: "broadcast", modules: selectedModules() }));
    }
    localStorage.setItem("jobV12", session.job);
    poll();
  } catch (error) {
    fail(error);
  }
}
$("start").onclick = () => start(false);
$("demo").onclick = () => start(true);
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
  session.job = localStorage.getItem("jobV12");
  const { samples, model: state, pose } = await api("/api/samples");
  configureModels(state, pose);
  samples.forEach((name, i) => $("samples").add(new Option(name, String(i))));
  show("sample-box", !!samples.length);
  if (samples.length && !session.file) {
    $("samples").value = String(Math.min(3, samples.length - 1));
    sample();
  }
  if (session.job) {
    lock(true);
    poll();
  }
}
init().catch(fail);
