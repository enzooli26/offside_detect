// Manual point selection, per-frame drafts and submission.
import { $, api, message } from "./ui.js";
import { session, view, drafts } from "./state.js";
import { canvas, draw, pointer } from "./canvas.js";
const names = [
  "接球人 A",
  "防守参考点 D",
  "球 B",
  "场线 1 · 起点",
  "场线 1 · 终点",
  "场线 2 · 起点",
  "场线 2 · 终点",
];
export function pointButtons() {
  $("points").replaceChildren(
    ...names.map((name, i) => {
      const b = document.createElement("button");
      b.textContent = name;
      b.classList.toggle("done", !!view.dots[i]);
      b.classList.toggle("active", view.active === i);
      b.onclick = () => {
        view.active = i;
        pointButtons();
      };
      return b;
    }),
  );
}
export function edit() {
  drafts.set(view.frame, {
    dots: view.dots,
    active: view.active,
    half: $("half").value,
    direction: $("direction").value,
  });
  view.estimate = null;
  view.editing = true;
  view.visible = true;
  $("toggle").textContent = "隐藏标记";
  $("verdict").textContent = "正在标记";
  message("当前帧有未保存的标记。");
  $("margin").textContent = "";
  $("reason").textContent = "确认触球、半场及防线。保存时按该帧的标记重新计算。";
  pointButtons();
  draw();
}
canvas.onclick = (e) => {
  const point = pointer(e);
  if (!point) return;
  const [x, y] = point;
  view.dots[view.active] = [x * session.result.review_size[0], y * session.result.review_size[1]].map(
    (v) => Math.floor(v * 10) / 10,
  );
  view.active = (view.active + 1) % names.length;
  edit();
};
$("half").onchange = $("direction").onchange = edit;
$("clear").onclick = () => {
  view.dots = [];
  view.active = 0;
  edit();
};

export function bindReview(seek) {
  $("save").onclick = async () => {
    if (!view.loaded || view.saving) return;
    if (![0, 1, 2, 3, 4].every((i) => view.dots[i]) || !!view.dots[5] !== !!view.dots[6]) {
      message("请补齐三处位置和每条参考线的两个端点。", true);
      return;
    }
    const data = {
      frame: view.frame,
      direction: $("direction").value,
      half: $("half").value,
      attacker: view.dots[0],
      defender: view.dots[1],
      ball: view.dots[2],
      reference: [...view.dots[3], ...view.dots[4]],
      second: view.dots[5] ? [...view.dots[5], ...view.dots[6]] : null,
    };
    try {
      view.saving = true;
      session.result = await api("/api/jobs/" + session.job + "/review", JSON.stringify(data));
      drafts.delete(data.frame);
      view.saving = false;
      seek(data.frame);
      message("复核已保存到 JSON。可单独保存划线画面。");
    } catch (error) {
      message(error.message, true);
    } finally {
      view.saving = false;
    }
  };
}
