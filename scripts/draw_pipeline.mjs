/**
 * Rebuild the README figure with Node 22+ and sharp 0.35.
 *   npm install --no-save --no-package-lock sharp@0.35.5
 *   node scripts/draw_pipeline.mjs
 *
 * Under docs/assets/tiles, use input.png, mask.png (white holes), prior.png
 * (composited preview), and z1.png, z2.png, z3.png from the same example. The SVG
 * embeds the original PNGs to remain portable.
 * Pass --schematic to use symbolic feature grids in place of photographs.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const sharp = createRequire(import.meta.url)("sharp");
const assets = new URL("../docs/assets/", import.meta.url);
const width = 1760;
const height = 954;
const ink = "#151f31";
const muted = "#3d4d65";
const hint = "#17786f";
const latent = "#bb510d";
const up = "#3571b9";
const hard = "#7854a2";
const soft = "#32845b";
const parts = [];
function emit(s) { parts.push(s); }
function rect(x, y, w, h, fill, stroke = "none", r = 0) {
  emit(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}" stroke-width="1.5"/>`);
}
function label(x, y, text, size = 21, weight = 400, fill = ink, anchor = "middle") {
  emit(`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}">${text}</text>`);
}
function math(s) {
  return `<tspan font-family="Times New Roman, Liberation Serif, serif" font-style="italic">${s}</tspan>`;
}
function path(d, stroke, w = 2, dash = "", fill = "none") {
  emit(`<path d="${d}" fill="${fill}" stroke="${stroke}" stroke-width="${w}" stroke-dasharray="${dash || "none"}"/>`);
}
function arrow(x1, y1, x2, y2, color = ink, dash = "") {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const dx = Math.cos(angle), dy = Math.sin(angle);
  const x = x2 - 10 * dx, y = y2 - 10 * dy;
  path(`M${x1} ${y1} L${x} ${y}`, color, 2.25, dash);
  path(`M${x2} ${y2} l${-12*dx + 5.5*dy} ${-12*dy - 5.5*dx} l${-11*dy} ${11*dx} Z`, "none", 0, "", color);
}
function dot(x, y, color) {
  emit(`<circle cx="${x}" cy="${y}" r="3.6" fill="${color}"/>`);
}
function box(x, y, w, h, lines, fill, edge, size = 20) {
  rect(x - w/2, y - h/2, w, h, fill, edge, 4);
  lines.forEach((line, i) => label(x, y + (i - (lines.length-1)/2)*24 + size*0.34,
      line, size, i === 0 ? 700 : 400));
}
function tile(name, cx, cy, side) {
  const x = cx - side/2, y = cy - side/2;
  if (process.argv.includes("--schematic")) {
    // Draw tensors symbolically so a diagram can also be built without inference.
    const mask = name === "mask";
    const known = mask ? ink : "#c4dcf5";
    const inside = mask ? "white" : name === "input" ? "#f7f8fa" : "#ffe2c5";
    emit(`<g transform="translate(${x} ${y}) scale(${side / 112})">`);
    rect(0, 0, 112, 112, known, muted);
    if (name !== "prior") rect(24, 24, 64, 64, inside, muted);
    for (let i = 8; i < 112; i += 8) {
      path(`M0 ${i} h112 M${i} 0 v112`, mask ? "#68717b" : "#809ab7", 0.42);
    }
    if (name === "prior" || name.startsWith("z")) {
      const symbol = name === "prior" ? "P" : "I" + "₀₁₂₃"[Number(name[1])];
      label(56, 65, math(symbol), 27, 700);
    }
    emit("</g>");
    return;
  }
  const data = readFileSync(new URL(`tiles/${name}.png`, assets)).toString("base64");
  emit(`<image x="${x}" y="${y}" width="${side}" height="${side}" xlink:href="data:image/png;base64,${data}"/>`);
  rect(x, y, side, side, "none", "#c1c9d3");
}

// Face width denotes channel depth. The spatial axes are vertical and oblique.
const features = ["#d8e8f9", "#edf6ff", "#a9cceb", "#527593"];
const prior = ["#e1e4e9", "#f3f5f8", "#bec6d0", "#627081"];
const noise = ["#ffdbb7", "#ffedd9", "#f2a46c", "#b46834"];
function slab(cx, cy, w, h, depth, colors = features) {
  const x = cx - (w + depth)/2, y = cy - (h - depth)/2;
  const [front, top, side, stroke] = colors;
  const bevel = `l${depth} ${-depth}`;
  path(`M${x} ${y} ${bevel} h${w} l${-depth} ${depth} Z`, stroke, 1.35, "", top);
  path(`M${x+w} ${y} ${bevel} v${h} l${-depth} ${depth} Z`, stroke, 1.35, "", side);
  path(`M${x} ${y} h${w} v${h} h-${w} Z`, stroke, 1.35, "", front);
}

emit(`<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
  width="${width}" height="${height}" viewBox="0 0 ${width} ${height}"
  font-family="Arial, Liberation Sans, sans-serif" stroke-linejoin="round"
  role="img" aria-labelledby="title desc">
<title id="title">PD-GAN generator for diverse image inpainting</title>
<desc id="desc">Frozen CSA predicts a coarse RGB prior P. The preview composites P
with known pixels. Every decoder block receives the raw prediction and the valid
mask. A linear layer projects a 128-dimensional
latent vector onto an 8×8 grid. Seven SPDNorm blocks process features at resolutions
8, 16, 16, 32, 64, 128 and 256. The same latent vector modulates features inside
the hole at the second 16×16 block and the 32×32 and 64×64 blocks. Each block uses
hard confidence on the main path and learned soft confidence on the shortcut.
Each completion retains all known pixels.</desc>`);
rect(0, 0, width, height, "white");
label(30, 45, "PD-GAN", 37, 700, ink, "start");
path("M195 18 V48", "#c4cdd7");
label(218, 43, "Diverse image inpainting", 26, 400, muted, "start");

// The tile shows a composite for display. CSA supplies its raw prediction to every block.
const imageY = 185;
const flowY = 373;
path("M86 129 V120 M86 96 V76 H1460", muted);
arrow(1460, 76, 1460, 332, muted);
rect(694, 60, 196, 32, "white");
label(792, 82, "Copy known pixels", 21, 400, muted);
tile("input", 86, imageY, 112);
tile("mask", 234, imageY, 112);
label(86, 116, "Masked RGB", 20, 700);
label(160, 193, "+", 30);
label(234, 116, `Hole mask ${math("M")}`, 20, 700);
label(462, 116, "Frozen CSA stage 1", 21, 700);
arrow(300, imageY, 339, imageY);
const uShape = [62, 45, 30, 21, 14, 21, 30, 45, 62];
uShape.forEach((h, i) => slab(359 + 26*i, imageY, 10, h, Math.round(5 + h/8), prior));
arrow(584, imageY, 623, imageY);
tile("prior", 689, imageY, 112);
label(689, 116, `${math("P")} (composited preview)`, 20, 700);

// Fill in the missing region and preserve the original known pixels.
label(1640, 53, "Completions", 25, 700);
path("M1536 149 V469", ink, 2.25);
for (let i = 0; i < 3; i++) {
  const y = 149 + 160*i;
  arrow(1536, y, 1555, y);
  tile(`z${i+1}`, 1633, y, 148);
  label(1730, y + 7, math(["z₁", "z₂", "z₃"][i]), 23);
}

// Two conditioning routes are shared across blocks, with five upsampling steps.
label(1092, 129, "SPDNorm decoder", 27, 700);
slab(863, 177, 13, 26, 12);
label(894, 184, "Residual block", 21, 400, ink, "start");
arrow(1075, 177, 1129, 177, up);
label(1145, 184, "Nearest upsampling ×2", 21, 400, ink, "start");
label(1092, 241, `Raw prior ${math("P")} and valid mask 1 − ${math("M")} at each resolution`, 22, 700, hint);
path("M234 242 V265 H1230 M689 242 V265", hint, 2.3, "8 5");
dot(689, 265, hint);

const blocks = [
  // x, spatial resolution, slab width, height and depth
  [360,   8, 48,  32, 14],
  [505,  16, 46,  45, 18],
  [650,  16, 46,  45, 18],
  [795,  32, 38,  62, 25],
  [940,  64, 32,  81, 32],
  [1085,128, 24, 104, 42],
  [1230,256, 16, 132, 52],
];
for (const [i, [x, res, w, h, d]] of blocks.entries()) {
  const top = flowY - (h + d)/2;
  const bottom = flowY + (h + d)/2;
  arrow(x, 265, x, top + Math.max(0, (d-w)/2) - 5, hint, "8 5");
  dot(x, 265, hint);
  slab(x, flowY, w, h, d);
  label(x, bottom + 27, `${res}×${res}`, 20);
  if (i > 0) {
    const [prev, r, pw, , pd] = blocks[i - 1];
    arrow(prev + (pw + pd)/2 + 6, flowY, x - (w + d)/2 - 6, flowY, res > r ? up : ink);
  }
  if (i >= 2 && i <= 4) {
    arrow(x, 517, x, bottom + 38, latent);
    dot(x, 517, latent);
  }
}
box(1333, flowY, 86, 76, ["RGB", "head"], "#e4f0fc", "#5e85ab");
box(1460, flowY, 122, 76, ["Composite", "with mask"], "#f5f7fa", muted);
arrow(1269, flowY, 1287, flowY);
arrow(1379, flowY, 1396, flowY);
path("M1522 373 H1536", ink, 2.25);
dot(1536, flowY, ink);

// A standard Gaussian is drawn once per completion.
const gaussian = [];
for (let x = -50; x <= 50; x++) {
  gaussian.push(`${85 + x} ${(397 - 53*Math.exp(-0.5*(x/16)**2)).toFixed(2)}`);
}
path(`M${gaussian.join(" L")}`, latent, 2.1, "", "#ffebd9");
path("M30 397 H140", muted, 1.5);
label(85, 430, `${math("N")}(0, I)`, 24);
arrow(132, flowY, 161, flowY);
slab(186, flowY, 24, 26, 14, noise);
label(186, 331, `128-D ${math("z")}`, 23, 700);
arrow(211, flowY, 237, flowY);
box(270, flowY, 58, 48, ["FC"], "#f5f7fa", muted);
arrow(302, flowY, 324, flowY);
path("M186 398 V517 H940", latent, 2.25);
label(405, 501, `Reuse ${math("z")} inside the hole`, 22, 700, latent);

path("M30 561 H1730 M1008 581 V927", "#bdc9d6", 1.8, "7 5");

// Residual block: no activation before the 1x1 shortcut convolution.
label(30, 607, "SPDNorm residual block", 27, 700, ink, "start");
const conditions = `Raw ${math("P")} and valid mask 1 − ${math("M")}`;
label(323, 651, conditions, 21, 700, hint);
path("M173 667 H471", hint, 2.2, "8 5");
for (const x of [173, 471]) arrow(x, 667, x, 691, hint, "8 5");
const y = 730;
slab(53, y, 12, 44, 20);
label(53, 790, math("x"), 27);
dot(90, y, muted);
arrow(73, y, 108, y, muted);
for (const x of [173, 471]) {
  box(x, y, 125, 72, ["Hard", "SPDNorm"], "#e9e0f8", hard);
}
for (const x of [322, 775]) {
  box(x, y, 126, 72, ["Leaky ReLU", "3×3 Conv"], "#e6f0fb", "#5e85ab", 19);
}
box(622, y, 119, 72, ["Gated", "affine"], "#ffe6ce", latent);
for (const [a,b] of [[238,256],[388,407],[537,560],[685,709],[841,866]]) arrow(a, y, b, y, muted);
label(622, 649, `${math("z")} and mask ${math("M")}`, 21, 700, latent);
arrow(622, 657, 622, 691, latent);
emit('<circle cx="888" cy="730" r="19" fill="white" stroke="#3d4d65" stroke-width="2.2"/>');
path("M877 730 H899 M888 719 V741", ink, 2.5);
arrow(909, y, 931, y, muted);
slab(956, y, 12, 44, 20);
label(956, 790, math("y"), 27);
path("M90 730 V838", muted, 2.25);
arrow(90, 838, 257, 838, muted);
box(322, 838, 125, 66, ["Soft", "SPDNorm"], "#def2e5", soft);
box(496, 838, 154, 66, ["1×1 Conv"], "#e6f0fb", "#5e85ab");
arrow(388, 838, 416, 838, muted);
path("M574 838 H888", muted, 2.25);
arrow(888, 838, 888, 752, muted);
arrow(322, 900, 322, 874, hint, "8 5");
label(322, 922, conditions, 21, 700, hint);
label(719, 900, "Gated affine at the three marked blocks", 20, 700, latent);
label(719, 931, math("h ← h + G(M) · [s(z) · h + b(z)]"), 26);

// Hard and soft confidence. The synthetic grid illustrates dilation rings.
label(1040, 607, "Confidence-weighted SPDNorm", 27, 700, ink, "start");
label(1382, 657, `(1 + ${math("D")} γ(${math("P")})) · Norm(${math("x")}) + ${math("D")} β(${math("P")})`, 28);
path("M1040 681 H1730 M1040 806 H1730", "#d4dce6", 1.25);
label(1040, 723, `Hard ${math("D")}`, 22, 700, hard, "start");
label(1040, 757, "Mask dilation", 20, 400, muted, "start");
for (const [x, colors] of [
  [1200, [ink, "#fff", "#fff", "#fff", "#fff"]],
  [1341, ["#654287", "#a78acc", "#c6b3e2", "#ded3ef", "#f0ecf9"]],
]) {
  colors.forEach((color, i) => rect(x + i*9, 698 + i*9, 90-i*18, 90-i*18, color));
  for (let i = 9; i < 90; i+=9) {
    path(`M${x+i} 698 v90 M${x} ${698+i} h90`, "#b7a7ca", 0.55);
  }
}
arrow(1298, 743, 1333, 743, muted);
label(1457, 720, "1 on known pixels", 21, 400, ink, "start");
label(1457, 750, `4⁻ⁱ on dilation ring ${math("i")}`, 21, 400, ink, "start");
label(1457, 780, "2 or 4 rings per block", 20, 400, muted, "start");
label(1040, 853, `Soft ${math("D")}`, 22, 700, soft, "start");
label(1040, 885, "Learned gate", 20, 400, muted, "start");
slab(1221, 860, 12, 41, 17);
slab(1258, 860, 12, 41, 17);
label(1240, 916, math("[F(P), x]"), 23);
arrow(1284, 860, 1316, 860, muted);
box(1386, 860, 130, 71, ["3×3 Conv", "Sigmoid"], "#def2e5", soft);
arrow(1455, 860, 1483, 860, muted);
label(1598, 850, "Gate value in holes", 21);
label(1598, 882, "1 elsewhere", 21);

emit("</svg>");
const svg = parts.join("\n") + "\n";
writeFileSync(new URL("pdgan-pipeline.svg", assets), svg);
await sharp(Buffer.from(svg), { density: 144 }).removeAlpha().png({ compressionLevel: 9 })
  .toFile(fileURLToPath(new URL("pdgan-pipeline.png", assets)));
