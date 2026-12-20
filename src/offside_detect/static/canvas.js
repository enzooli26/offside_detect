// Decode only the latest requested frame. Paint in analysis coordinates.
import { $, stage, message } from "./ui.js";
import { session, view, at, reviewed, broadcast } from "./state.js";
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
const loupe = $("loupe"),
  zoom = loupe.getContext("2d");
export const canvas = $("picture");
const context = canvas.getContext("2d");
export async function load(src, caption) {
  const token = ++view.requestId;
  loupe.hidden = true;
  view.loaded = false;
  const incoming = new Image();
  incoming.src = src;
  try {
    await incoming.decode();
  } catch {
    if (token === view.requestId) message("画面无法加载，请尝试另一帧。", true);
    return;
  }
  if (token !== view.requestId) return;
  view.image = incoming;
  view.loaded = true;
  canvas.width = view.image.naturalWidth;
  canvas.height = view.image.naturalHeight;
  stage("picture", caption);
  draw();
}
export function draw() {
  if (!view.image || !view.loaded) return;
  context.drawImage(view.image, 0, 0);
  if (!broadcast() || !view.visible) return;
  const [w, h] = session.result.review_size;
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
  if (!view.editing && !reviewed()) {
    const players = at()?.evidence.players || [];
    const frameTracks = session.result.tracking?.frames[view.frame] || [];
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
  if (view.estimate) line(...view.estimate.line, "#c0ff61");
  line(view.dots[3], view.dots[4], "#eef4ec", true);
  line(view.dots[5], view.dots[6], "#eef4ec", true);
  view.dots.forEach((p, i) => {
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
export function pointer(e) {
  if (!broadcast() || !view.loaded || view.saving) return;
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
    view.image,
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
$("toggle").onclick = () => {
  view.visible = !view.visible;
  $("toggle").textContent = view.visible ? "隐藏标记" : "显示标记";
  draw();
};
$("png").onclick = () => {
  if (!view.loaded) return;
  const link = document.createElement("a");
  link.download = "review-" + view.frame + ".png";
  link.href = canvas.toDataURL();
  link.click();
};
