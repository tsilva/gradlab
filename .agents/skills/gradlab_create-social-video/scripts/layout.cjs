const out = Buffer.alloc(1080 * 1920 * 3);
let f, stride;
const sky = 0x5693f7,
  ink = 0x15141c,
  white = 0xfff9ec,
  gold = 0xffd132,
  red = 0xd82722,
  cream = 0xe0ded3,
  black = 0x222226;
function rect(x, y, w, h, c) {
  x = Math.round(x);
  y = Math.round(y);
  w = Math.round(w);
  h = Math.round(h);
  const clr = Buffer.from([(c >> 16) & 255, (c >> 8) & 255, c & 255]);
  for (let j = Math.max(y, 0); j < Math.min(1920, y + h); j++)
    if (x + w > 0 && x < 1080)
      out.fill(
        clr,
        (j * 1080 + Math.max(0, x)) * 3,
        (j * 1080 + Math.min(1080, x + w)) * 3,
      );
}
function pix(x, y, w, h, r, c) {
  rect(x + r, y, w - 2 * r, h, c);
  rect(x, y + r, w, h - 2 * r, c);
  if (r > 4)
    rect(
      x + Math.floor(r * 0.4),
      y + Math.floor(r * 0.4),
      w - 2 * Math.floor(r * 0.4),
      h - 2 * Math.floor(r * 0.4),
      c,
    );
}
function disc(x, y, r, c) {
  for (let j = -r; j <= r; j += 2) {
    const z = Math.round(Math.sqrt(r * r - j * j) / 2) * 2;
    rect(x - z, y + j, z * 2, 2, c);
  }
}
function crop(x, y, w, h, X, Y, W, H) {
  for (let j = 0; j < H; j++)
    for (let i = 0; i < W; i++) {
      if (X + i < 0 || X + i > 1079) continue;
      const a =
        ((y + Math.floor(((j + 0.5) * h) / H)) * stride +
          x +
          Math.floor(((i + 0.5) * w) / W)) *
        3;
      const b = ((Y + j) * 1080 + X + i) * 3;
      out[b] = f[a];
      out[b + 1] = f[a + 1];
      out[b + 2] = f[a + 2];
    }
}
const chars = {
  A: [28, 54, 99, 99, 127, 99, 99],
  B: [126, 99, 99, 126, 99, 99, 126],
  C: [62, 99, 96, 96, 96, 99, 62],
  D: [124, 102, 99, 99, 99, 102, 124],
  E: [127, 96, 96, 126, 96, 96, 127],
  F: [127, 96, 96, 126, 96, 96, 96],
  G: [62, 99, 96, 111, 99, 99, 62],
  H: [99, 99, 99, 127, 99, 99, 99],
  I: [63, 12, 12, 12, 12, 12, 63],
  J: [63, 6, 6, 6, 6, 102, 60],
  K: [99, 102, 108, 120, 108, 102, 99],
  L: [96, 96, 96, 96, 96, 96, 127],
  M: [99, 119, 127, 107, 99, 99, 99],
  N: [99, 115, 123, 111, 103, 99, 99],
  O: [62, 99, 99, 99, 99, 99, 62],
  P: [126, 99, 99, 126, 96, 96, 96],
  Q: [62, 99, 99, 99, 107, 102, 61],
  R: [126, 99, 99, 126, 108, 102, 99],
  S: [62, 99, 96, 62, 3, 99, 62],
  T: [63, 63, 12, 12, 12, 12, 12],
  U: [99, 99, 99, 99, 99, 99, 62],
  V: [99, 99, 99, 99, 54, 54, 28],
  W: [99, 99, 99, 107, 127, 119, 99],
  X: [99, 99, 54, 28, 54, 99, 99],
  Y: [51, 51, 51, 30, 12, 12, 12],
  Z: [127, 3, 6, 28, 48, 96, 127],
  "!": [7, 7, 7, 7, 6, 0, 6],
  "-": [0, 0, 0, 63, 0, 0, 0],
  1: [12, 28, 12, 12, 12, 12, 63],
  2: [62, 99, 3, 30, 48, 96, 127],
  0: [62, 103, 111, 107, 123, 115, 62],
  " ": [0, 0, 0, 0, 0, 0, 0],
};
function bitmap(
  str,
  x,
  y,
  dx,
  dy,
  color,
  gap = 1,
  ol = 0,
  extrude = 0,
  align = "m",
  italic = 0,
) {
  const cw = (l) =>
    l == " " ? 4 : "!.,".includes(l) ? 3 : "ITY-1".includes(l) ? 6 : 7;
  const w = ([...str].reduce((a, l) => a + cw(l) + gap, 0) - gap) * dx;
  x = Math.round(x - (align == "m" ? w / 2 : align == "r" ? w : 0));
  let pixels = [];
  for (let ch of str) {
    let width = cw(ch);
    for (let j = 0; j < 7; j++)
      for (let i = 0; i < width; i++)
        if (chars[ch][j] & (1 << (width - i - 1)))
          pixels.push([x + i * dx + (6 - j) * italic, y + j * dy, j]);
    x += (width + gap) * dx;
  }
  if (ol)
    for (let [x0, y0, j] of pixels)
      rect(x0 - ol, y0 - ol, dx + 2 * ol, dy + 2 * ol + extrude, ink);
  if (extrude)
    for (let [x0, y0, j] of pixels)
      rect(x0, y0 + extrude, dx, dy, color === gold ? 0xc15716 : 0x8881bd);
  for (let [x0, y0, j] of pixels) rect(x0, y0, dx, dy, color);
}
function tri(x, y, r, d, c) {
  for (let i = 0; i < r; i += 4) {
    if (d == 1) rect(x + i, y - r + i, 4, 2 * (r - i), c);
    if (d == 2) rect(x - i, y - r + i, 4, 2 * (r - i), c);
    if (d == 3) rect(x - r + i, y + i, 2 * (r - i), 4, c);
    if (d == 4) rect(x - r + i, y - i, 2 * (r - i), 4, c);
  }
}

function hardware(held) {
  rect(0, 0, 1080, 1920, sky);
  // Injection-molded console lip and cartridge vents
  rect(0, 0, 1080, 151, cream);
  rect(0, 0, 1080, 8, white);
  rect(0, 128, 1080, 15, 0x9b9a97);
  rect(0, 143, 1080, 10, ink);
  rect(0, 153, 1080, 6, 0x363843);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 8; j++)
      rect(61 + 22 * i - 3 * j, 38 + 7 * j, 16, 7, red);
  bitmap("GRADLAB", 139, 38, 7, 8, red, 1, 0, 0, "l", 1);
  for (let i = 0; i < 12; i++) {
    let x = 747 + i * 23;
    rect(x, 0, 15, 100, 0xaaa79f);
    rect(x + 3, 0, 12, 95, 0x37363a);
    rect(x + 3, 0, 12, 14, ink);
    rect(x + 15, 0, 3, 100, 0xf7f4e9);
  }
  rect(601, 51, 44, 25, 0x8c8787);
  rect(605, 54, 36, 19, ink);
  rect(610, 58, 26, 10, 0xff3d25);
  bitmap("P1", 662, 52, 3, 3, 0x413d40, 1, 0, 0, "l");
  // Controller deck
  rect(0, 1385, 1080, 535, cream);
  rect(0, 1385, 1080, 10, ink);
  rect(0, 1395, 1080, 7, white);
  pix(34, 1422, 1012, 350, 17, 0xf7f3e7);
  pix(34, 1417, 1012, 349, 17, 0x928e8c);
  pix(38, 1421, 1004, 341, 14, black);
  const gray = 0x787777;
  for (let [j, h] of [
    [1421, 32],
    [1463, 39],
    [1512, 47],
    [1662, 42],
    [1714, 48],
  ])
    pix(385, j, 286, h, 7, gray);
  pix(385, 1569, 286, 83, 10, cream);
  pix(391, 1575, 274, 70, 6, 0xb7b4af);
  for (let [x, s] of [
    [460, "SELECT"],
    [598, "START"],
  ]) {
    bitmap(s, x, 1525, 2, 3, 0x1b171b);
    pix(x - 48, 1591, 96, 41, 17, 0x928d89);
    pix(x - 48, 1586, 96, 39, 17, 0x0c0b10);
    pix(x - 42, 1589, 84, 26, 11, 0x343338);
    rect(x - 34, 1591, 68, 4, 0x605e62);
  }
  const cx = 209,
    cy = 1587;
  for (let [r, half, c, off] of [
    [139, 53, cream, 0],
    [132, 46, 0x08070b, 0],
    [126, 40, 0x505054, -3],
    [125, 39, 0x1b1b20, 3],
  ]) {
    pix(cx - r, cy - half + off, 2 * r, 2 * half, 5, c);
    pix(cx - half, cy - r + off, 2 * half, 2 * r, 5, c);
  }
  disc(cx, cy, 34, 0x3f3c41);
  disc(cx, cy - 2, 30, 0x0c0c10);
  tri(cx - 66, cy, 30, 2, 0x636163);
  tri(cx, cy - 66, 30, 4, 0x636163);
  tri(cx, cy + 68, 30, 3, 0x636163);
  function key(a, b, on) {
    if (on) {
      pix(a + 39, b - 37, 86, 75, 5, 0xe68c14);
      pix(a + 40, b - 37, 85, 69, 4, gold);
    }
    tri(a + 68, b, 32, 1, on ? ink : gray);
  }
  if (held.includes("left")) {
    pix(cx - 125, cy - 37, 86, 75, 5, 0xe68c14);
    pix(cx - 125, cy - 37, 85, 69, 4, gold);
    tri(cx - 68, cy, 32, 2, ink);
  }
  key(cx, cy, held.includes("right"));
  for (let [x, s] of [
    [781, "B"],
    [936, "A"],
  ]) {
    let on = held.includes(s.toLowerCase());
    pix(x - 69, 1531, 138, 141, 10, cream);
    disc(x, 1602, 64, 0x0d0a11);
    disc(x, 1602, 58, 0xb41f28);
    disc(x, 1599, 54, 0xeb2531);
    if (on) {
      disc(x, 1600, 48, 0xff8c1b);
      disc(x, 1596, 44, gold);
      rect(x - 20, 1558, 40, 6, 0xfff9bc);
    }
    bitmap(s, x, 1580, 5, 5, on ? ink : white);
    rect(x - 22, 1696, 44, 12, on ? gold : 0x545157);
  }
  rect(0, 1784, 1080, 9, 0x999693);
  rect(0, 1793, 1080, 9, 0x363539);
  rect(0, 1802, 1080, 118, 0x706f72);
  rect(0, 1802, 1080, 6, 0x929193);
  for (let j = 0; j < 4; j++) {
    rect(0, 1830 + j * 22, 1080, 9, 0x454448);
    rect(0, 1839 + j * 22, 1080, 4, 0x88868b);
  }
}
Object.assign(chars, {
  3: [126, 3, 3, 30, 3, 99, 62],
  4: [14, 30, 54, 102, 127, 6, 6],
  5: [127, 96, 126, 3, 3, 99, 62],
  6: [30, 48, 96, 126, 99, 99, 62],
  7: [127, 3, 6, 12, 24, 24, 24],
  8: [62, 99, 99, 62, 99, 99, 62],
  9: [62, 99, 99, 63, 3, 6, 60],
  ",": [0, 0, 0, 0, 6, 6, 4],
  ".": [0, 0, 0, 0, 0, 6, 6],
  "?": [62, 99, 3, 14, 24, 0, 24],
  "%": [114, 84, 116, 8, 23, 21, 39],
  "+": [0, 12, 12, 63, 12, 12, 0],
});
Object.assign(chars, { "/": [1, 2, 4, 8, 16, 32, 64] });
function line(text, y, size, color = white) {
  const maxWidth = [...text].length * 9;
  if (
    !text.trim() ||
    [...text].some((c) => !Object.hasOwn(chars, c)) ||
    maxWidth > 324
  )
    throw Error("Unsupported or long title " + text);
  const dx = Math.min(size, Math.floor(990 / maxWidth));
  bitmap(text, 540, y, dx, Math.min(size + 2, dx + 3), color, 1.5, 6, 8);
}
const deck = new Map();
function render(rgb, width, height, title, buttons, theme, step, points, continuous = false) {
  f = rgb;
  stride = width;
  if (theme === "smb-nes-v2") {
    if (buttons !== null) {
      if (!deck.has(buttons)) {
        hardware(buttons.split(" "));
        deck.set(buttons, Buffer.from(out.subarray(1385 * 3240)));
      }
      deck.get(buttons).copy(out, 1385 * 3240);
    } else {
      hardware([]);
      rect(0, 1402, 1080, 382, cream);
      for (let j = 0; j < 20; j++) rect(140 + j * 41, 1470, 20, 210, 0x928e8c);
    }
    rect(0, 159, 1080, 1226, sky);
    if (continuous) {
      // Preserve the full playfield when Mario jumps into the HUD.
      crop(0, 0, 240, 224, 0, 377, 1080, 1008);
    } else {
      crop(0, 4, 240, 20, 0, 184, 1080, 90);
      crop(0, 24, 240, 200, 0, 485, 1080, 900);
    }
  } else {
    rect(0, 0, 1080, 1920, ink);
    bitmap("GRADLAB", 540, 112, 7, 8, gold);
    const scale = Math.min(1080 / width, 940 / height);
    const w = Math.round(width * scale),
      h = Math.round(height * scale);
    crop(
      0,
      0,
      width,
      height,
      Math.floor((1080 - w) / 2),
      Math.floor((1850 - h) / 2),
      w,
      h,
    );
  }
  line(title[0], continuous ? 181 : 296, 10);
  line(title[1], continuous ? 273 : 386, 10, gold);
  if (points.length) {
    const row = points.find((p) => p.step === step);
    const stepText = step >= 1e6 ? (step / 1e6).toFixed(1) + "M" : String(step);
    const label =
      stepText + " STEPS  " + row.clears + "/" + row.episodes + " CLEARS";
    rect(0, 1784, 1080, 136, black);
    bitmap(
      label,
      540,
      1798,
      Math.min(4, Math.floor(980 / (label.length * 8))),
      4,
      white,
    );
    // Show only observations available by this checkpoint. The vertical scale is 0 to 1.
    const first = points[0].step,
      last = points.at(-1).step;
    rect(90, 1893, 900, 4, grayLine);
    for (const p of points) {
      if (p.step > step) break;
      const x =
        first === last
          ? 540
          : 90 + Math.round((900 * (p.step - first)) / (last - first));
      const h = Math.round((48 * p.clears) / p.episodes);
      rect(x - 4, 1893 - h, 8, h, grayLine);
      disc(x, 1893 - h, p === row ? 10 : 6, p === row ? gold : white);
    }
  }
  return out;
}
const grayLine = 0x86848c;
module.exports = render;
