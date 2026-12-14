// Gradio sends a new revision on image or mask replacement. All brush work
// stays local to this browser tab. Only the transparent overlay is sent back.
const find = selector => element.querySelector(selector);
const view = find("canvas");
const ctx = view.getContext("2d");
const mask = document.createElement("canvas");
const side = view.width;
mask.width = mask.height = side;
const paint = mask.getContext("2d", {willReadFrequently: true});
const placeholder = find("[data-empty]");
const brush = find("[data-brush]");
const erase = find("[data-erase]");
const undo = find("[data-undo]");
const clear = find("[data-clear]");
const radius = find("[data-diameter]");
const ring = find("[data-ring]");
const snapshots = [];
let image = null, revision = null, stroke = null, erasing = false;

function controls() {
  for (const entry of [brush, erase, undo, clear, radius]) entry.disabled = !image;
  undo.disabled = !snapshots.length;
  brush.setAttribute("aria-pressed", String(!erasing));
  erase.setAttribute("aria-pressed", String(erasing));
  placeholder.hidden = Boolean(image);
  view.style.cursor = image ? "none" : "default";
  find("[data-pixels]").textContent = radius.value + " px";
}

function draw() {
  ctx.clearRect(0, 0, side, side);
  if (image) {
    ctx.drawImage(image, 0, 0);
    ctx.drawImage(mask, 0, 0);
  }
}

function publish() {
  props.value = JSON.stringify({revision, mask: mask.toDataURL("image/png")});
  controls();
  draw();
}

function remember(before) {
  snapshots.push(before);
  if (snapshots.length > 24) snapshots.shift();
}

function decode(src) {
  return new Promise((resolve, reject) => {
    if (!src?.startsWith("data:image/png;base64,")) return reject();
    const img = new Image();
    img.onload = () => img.width === side && img.height === side ? resolve(img) : reject();
    img.onerror = reject;
    img.src = src;
  });
}

async function replace(value) {
  if (!value) return;
  let state;
  try { state = JSON.parse(value); } catch { return; }
  if (!state?.background || !state.revision || state.revision === revision) return;
  revision = state.revision;
  image = stroke = null;
  erasing = false;
  snapshots.length = 0;
  ring.hidden = true;
  paint.clearRect(0, 0, side, side);
  placeholder.textContent = "Opening image…";
  controls();
  draw();
  try {
    const [bg, overlay] = await Promise.all([decode(state.background), decode(state.mask)]);
    if (state.revision !== revision) return;
    image = bg;
    paint.drawImage(overlay, 0, 0);
    controls();
    draw();
  } catch {
    if (state.revision === revision) placeholder.textContent = "Could not open image. Try a different file.";
  }
}

function position(event) {
  const bounds = view.getBoundingClientRect();
  const x = event.clientX - bounds.left, y = event.clientY - bounds.top;
  if (event.pointerType !== "touch") {
    ring.hidden = !image || x < 0 || x > bounds.width || y < 0 || y > bounds.height;
    ring.style.width = ring.style.height = radius.value * bounds.width / side + "px";
    ring.style.left = x + "px";
    ring.style.top = y + "px";
  }
  return {x: x * side / bounds.width, y: y * side / bounds.height};
}

function dab(point) {
  paint.globalCompositeOperation = stroke.erase ? "destination-out" : "source-over";
  paint.strokeStyle = paint.fillStyle = "#fff";
  paint.beginPath();
  if (stroke.last) {
    paint.lineWidth = stroke.diameter;
    paint.lineCap = "round";
    paint.moveTo(stroke.last.x, stroke.last.y);
    paint.lineTo(point.x, point.y);
    paint.stroke();
  } else {
    paint.arc(point.x, point.y, stroke.diameter / 2, 0, Math.PI * 2);
    paint.fill();
  }
  paint.globalCompositeOperation = "source-over";
  stroke.last = point;
}

view.addEventListener("pointerdown", event => {
  if (!image || stroke || event.button !== 0) return;
  event.preventDefault();
  view.setPointerCapture(event.pointerId);
  stroke = {id: event.pointerId, before: paint.getImageData(0, 0, side, side),
            erase: erasing, diameter: Number(radius.value)};
  dab(position(event));
  draw();
});
view.addEventListener("pointermove", event => {
  const point = position(event);
  if (stroke?.id === event.pointerId) { dab(point); draw(); }
});
view.addEventListener("pointerup", event => {
  if (stroke?.id !== event.pointerId) return;
  dab(position(event));
  remember(stroke.before);
  stroke = null;
  publish();
});
view.addEventListener("pointerleave", () => { ring.hidden = true; });
function cancel(event) {
  if (stroke?.id !== event.pointerId) return;
  paint.putImageData(stroke.before, 0, 0);
  stroke = null;
  draw();
}
view.addEventListener("pointercancel", cancel);
view.addEventListener("lostpointercapture", cancel);
brush.onclick = () => { erasing = false; controls(); };
erase.onclick = () => { erasing = true; controls(); };
radius.oninput = controls;
undo.onclick = () => {
  if (stroke || !snapshots.length) return;
  paint.putImageData(snapshots.pop(), 0, 0);
  publish();
};
clear.onclick = () => {
  if (!image || stroke) return;
  remember(paint.getImageData(0, 0, side, side));
  paint.clearRect(0, 0, side, side);
  erasing = false;
  publish();
};

controls();
replace(props.value);
watch("value", () => replace(props.value));
