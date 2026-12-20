// Shared DOM and local HTTP helpers.
export const $ = (id) => document.getElementById(id);
export function message(text = "", error = false) {
  $("feedback").textContent = text;
  $("feedback").classList.toggle("error", error);
}
export async function api(path, body) {
  const resp = await fetch(path, body === undefined ? {} : { method: "POST", body });
  const data = await resp.json();
  if (!resp.ok) throw Error(data.error || "请求失败");
  return data;
}
export function show(id, yes = true) {
  $(id).toggleAttribute("hidden", !yes);
}
export function stage(id, caption) {
  for (const key of ["picture", "pitch", "local"]) show(key, key === id);
  $("caption").textContent = caption || "";
  show("caption", !!caption);
}
