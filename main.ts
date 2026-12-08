// AgentQuest Passport — make.fun program/v1 image entry.
// Zero-dependency Node 22 program: parses subsetted Noto Sans TTFs with a
// hand-written outline parser, rasterizes them (plus vector shapes) with a
// hand-written anti-aliased scanline filler, and writes a 1024x1024 PNG.
//
// Pass 1 of 2: PNG encoder, supersampled canvas, TTF parser, text engine.

import * as fs from "node:fs";
import * as path from "node:path";
import * as zlib from "node:zlib";
import { fileURLToPath } from "node:url";

// ---------------------------------------------------------------- PNG out

const CRC_TABLE: Int32Array = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body), 0);
  return Buffer.concat([len, body, crc]);
}

function encodePNG(w: number, h: number, rgb: Uint8Array): Buffer {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // colour type: truecolour RGB
  const raw = Buffer.alloc(h * (1 + w * 3));
  for (let y = 0; y < h; y++) {
    const rowOff = y * (1 + w * 3);
    raw[rowOff] = 0; // filter: none
    raw.set(rgb.subarray(y * w * 3, (y + 1) * w * 3), rowOff + 1);
  }
  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", idat),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

// ---------------------------------------------------------------- canvas

type RGB = [number, number, number];
type Pt = [number, number];

class Canvas {
  readonly w: number;
  readonly h: number;
  readonly ss: number;
  readonly W: number;
  readonly H: number;
  px: Uint8Array;

  constructor(w: number, h: number, ss: number, bg: RGB) {
    this.w = w;
    this.h = h;
    this.ss = ss;
    this.W = w * ss;
    this.H = h * ss;
    this.px = new Uint8Array(this.W * this.H * 3);
    for (let i = 0; i < this.W * this.H; i++) {
      this.px[i * 3] = bg[0];
      this.px[i * 3 + 1] = bg[1];
      this.px[i * 3 + 2] = bg[2];
    }
  }

  // Fill a set of closed contours (logical coords) using the nonzero
  // winding rule, sampled at device-pixel centres, straight onto the
  // supersampled buffer (box downsampling later gives the anti-aliasing).
  fillPath(contours: Pt[][], color: RGB): void {
    const ss = this.ss;
    // Build device-space edges bucketed by their first scanline.
    interface Edge { x1: number; y1: number; x2: number; y2: number; dir: number }
    const buckets = new Map<number, Edge[]>();
    let minRow = Infinity;
    let maxRow = -Infinity;
    for (const contour of contours) {
      const n = contour.length;
      for (let i = 0; i < n; i++) {
        const [ax, ay] = contour[i];
        const [bx, by] = contour[(i + 1) % n];
        const x1 = ax * ss, y1 = ay * ss, x2 = bx * ss, y2 = by * ss;
        if (y1 === y2) continue;
        const lo = Math.min(y1, y2), hi = Math.max(y1, y2);
        const r0 = Math.max(0, Math.ceil(lo - 0.5));
        const r1 = Math.min(this.H - 1, Math.ceil(hi - 0.5) - 1);
        if (r1 < r0) continue;
        const e: Edge = { x1, y1, x2, y2, dir: y2 > y1 ? 1 : -1 };
        if (!buckets.has(r0)) buckets.set(r0, []);
        buckets.get(r0)!.push(e);
        if (r0 < minRow) minRow = r0;
        if (r1 > maxRow) maxRow = r1;
      }
    }
    if (minRow === Infinity) return;
    let active: Edge[] = [];
    const xs: number[] = [];
    const ds: number[] = [];
    for (let y = minRow; y <= maxRow; y++) {
      const fresh = buckets.get(y);
      if (fresh) active.push(...fresh);
      const yc = y + 0.5;
      active = active.filter((e) => yc < Math.max(e.y1, e.y2));
      if (active.length === 0) continue;
      xs.length = 0;
      ds.length = 0;
      for (const e of active) {
        const t = (yc - e.y1) / (e.y2 - e.y1);
        xs.push(e.x1 + t * (e.x2 - e.x1));
        ds.push(e.dir);
      }
      // Sort crossings by x, carrying winding directions along.
      const order = xs.map((_, i) => i).sort((a, b) => xs[a] - xs[b]);
      let winding = 0;
      let prevX = 0;
      const rowBase = y * this.W * 3;
      for (let k = 0; k < order.length; k++) {
        const idx = order[k];
        const x = xs[idx];
        if (winding !== 0) {
          const from = Math.max(0, Math.ceil(prevX - 0.5 + 0.5));
          const to = Math.min(this.W - 1, Math.ceil(x - 0.5 + 0.5) - 1);
          for (let xi = from; xi <= to; xi++) {
            const o = rowBase + xi * 3;
            this.px[o] = color[0];
            this.px[o + 1] = color[1];
            this.px[o + 2] = color[2];
          }
        }
        winding += ds[idx];
        prevX = x;
      }
    }
  }

  fillRect(x: number, y: number, w: number, h: number, color: RGB): void {
    this.fillPath([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]], color);
  }

  fillCircle(cx: number, cy: number, r: number, color: RGB): void {
    this.fillPath([circleContour(cx, cy, r)], color);
  }

  // Ring: outer contour wound one way, inner the other, so nonzero cancels.
  fillRing(cx: number, cy: number, rOuter: number, rInner: number, color: RGB): void {
    const outer = circleContour(cx, cy, rOuter);
    const inner = circleContour(cx, cy, rInner).reverse();
    this.fillPath([outer, inner], color);
  }

  // Thick polyline: one quad per segment plus discs at the joints.
  stroke(pts: Pt[], width: number, color: RGB): void {
    const half = width / 2;
    for (let i = 0; i + 1 < pts.length; i++) {
      const [ax, ay] = pts[i];
      const [bx, by] = pts[i + 1];
      const dx = bx - ax, dy = by - ay;
      const len = Math.hypot(dx, dy) || 1;
      const nx = (-dy / len) * half, ny = (dx / len) * half;
      this.fillPath([[[ax + nx, ay + ny], [bx + nx, by + ny], [bx - nx, by - ny], [ax - nx, ay - ny]]], color);
      this.fillCircle(ax, ay, half, color);
    }
    const [lx, ly] = pts[pts.length - 1];
    this.fillCircle(lx, ly, half, color);
  }

  downsample(): Uint8Array {
    const { w, h, ss, W } = this;
    const out = new Uint8Array(w * h * 3);
    const area = ss * ss;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let r = 0, g = 0, b = 0;
        for (let dy = 0; dy < ss; dy++) {
          const base = ((y * ss + dy) * W + x * ss) * 3;
          for (let dx = 0; dx < ss; dx++) {
            const o = base + dx * 3;
            r += this.px[o];
            g += this.px[o + 1];
            b += this.px[o + 2];
          }
        }
        const o = (y * w + x) * 3;
        out[o] = Math.round(r / area);
        out[o + 1] = Math.round(g / area);
        out[o + 2] = Math.round(b / area);
      }
    }
    return out;
  }
}

function circleContour(cx: number, cy: number, r: number, seg = 72): Pt[] {
  const pts: Pt[] = [];
  for (let i = 0; i < seg; i++) {
    const a = (i / seg) * Math.PI * 2;
    pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
  }
  return pts;
}

// ---------------------------------------------------------------- TTF

class TFont {
  unitsPerEm = 1000;
  numGlyphs = 0;
  private buf!: Buffer;
  private tableOff = new Map<string, number>();
  private loca: number[] = [];
  private glyfOff = 0;
  private advances: number[] = [];
  private cmapFmt = 0;
  private cmapOff = 0;

  static load(file: string): TFont {
    const f = new TFont();
    f.buf = fs.readFileSync(file);
    const b = f.buf;
    const u16 = (o: number) => b.readUInt16BE(o);
    const u32 = (o: number) => b.readUInt32BE(o);
    const numTables = u16(4);
    for (let i = 0; i < numTables; i++) {
      const rec = 12 + i * 16;
      const tag = b.toString("ascii", rec, rec + 4);
      f.tableOff.set(tag, u32(rec + 8));
    }
    const head = f.tableOff.get("head")!;
    f.unitsPerEm = u16(head + 18);
    const indexToLocFormat = b.readInt16BE(head + 50);
    const maxp = f.tableOff.get("maxp")!;
    f.numGlyphs = u16(maxp + 4);
    // loca
    const locaOff = f.tableOff.get("loca")!;
    f.glyfOff = f.tableOff.get("glyf")!;
    for (let g = 0; g <= f.numGlyphs; g++) {
      f.loca.push(indexToLocFormat === 1 ? u32(locaOff + g * 4) : u16(locaOff + g * 2) * 2);
    }
    // hmtx advances
    const hhea = f.tableOff.get("hhea")!;
    const numH = u16(hhea + 34);
    const hmtx = f.tableOff.get("hmtx")!;
    let last = 0;
    for (let g = 0; g < f.numGlyphs; g++) {
      if (g < numH) last = u16(hmtx + g * 4);
      f.advances.push(last);
    }
    // cmap: prefer format 12, fall back to format 4
    const cmap = f.tableOff.get("cmap")!;
    const nSub = u16(cmap + 2);
    let fmt4 = -1;
    for (let i = 0; i < nSub; i++) {
      const rec = cmap + 4 + i * 8;
      const sub = cmap + u32(rec + 4);
      const fmt = u16(sub);
      if (fmt === 12) { f.cmapFmt = 12; f.cmapOff = sub; break; }
      if (fmt === 4 && fmt4 < 0) fmt4 = sub;
    }
    if (f.cmapFmt === 0 && fmt4 >= 0) { f.cmapFmt = 4; f.cmapOff = fmt4; }
    return f;
  }

  glyphId(cp: number): number {
    const b = this.buf, u16 = (o: number) => b.readUInt16BE(o), u32 = (o: number) => b.readUInt32BE(o);
    if (this.cmapFmt === 12) {
      const o = this.cmapOff;
      const n = u32(o + 12);
      let lo = 0, hi = n - 1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        const g = o + 16 + mid * 12;
        const start = u32(g), end = u32(g + 4), base = u32(g + 8);
        if (cp < start) hi = mid - 1;
        else if (cp > end) lo = mid + 1;
        else return base + (cp - start);
      }
      return 0;
    }
    if (this.cmapFmt === 4) {
      const o = this.cmapOff;
      const segCount = u16(o + 6) / 2;
      const endOff = o + 14;
      let seg = -1;
      for (let i = 0; i < segCount; i++) if (cp <= u16(endOff + i * 2)) { seg = i; break; }
      if (seg < 0) return 0;
      const startOff = endOff + 2 + segCount * 2;
      const start = u16(startOff + seg * 2);
      if (cp < start) return 0;
      const deltaOff = startOff + segCount * 2;
      const delta = b.readInt16BE(deltaOff + seg * 2);
      const rangeOff = deltaOff + segCount * 2;
      const rangeVal = u16(rangeOff + seg * 2);
      if (rangeVal === 0) return (cp + delta) & 0xffff;
      const glyphIndexOff = rangeOff + seg * 2 + rangeVal + (cp - start) * 2;
      const gid = u16(glyphIndexOff);
      return gid === 0 ? 0 : (gid + delta) & 0xffff;
    }
    return 0;
  }

  advance(gid: number): number {
    return this.advances[gid] ?? this.unitsPerEm / 2;
  }

  // Glyph outline as contours of font-unit points (y up), curves flattened.
  outline(gid: number, depth = 0): Pt[][] {
    const b = this.buf;
    const start = this.glyfOff + this.loca[gid];
    const end = this.glyfOff + this.loca[gid + 1];
    if (start >= end || depth > 4) return [];
    const i16 = (o: number) => b.readInt16BE(o);
    const u16 = (o: number) => b.readUInt16BE(o);
    const nContours = i16(start);
    if (nContours < 0) {
      // Composite glyph: gather transformed component outlines.
      const out: Pt[][] = [];
      let p = start + 10;
      let more = true;
      while (more) {
        const flags = u16(p);
        const comp = u16(p + 2);
        p += 4;
        let dx = 0, dy = 0, sx = 1, sy = 1;
        if (flags & 0x0001) { dx = i16(p); dy = i16(p + 2); p += 4; }
        else { dx = b.readInt8(p); dy = b.readInt8(p + 1); p += 2; }
        if (!(flags & 0x0002)) { dx = 0; dy = 0; } // point matching: not in these subsets
        if (flags & 0x0008) { sx = sy = i16(p) / 16384; p += 2; }
        else if (flags & 0x0040) { sx = i16(p) / 16384; sy = i16(p + 2) / 16384; p += 4; }
        else if (flags & 0x0080) { p += 8; }
        for (const contour of this.outline(comp, depth + 1)) {
          out.push(contour.map(([x, y]) => [x * sx + dx, y * sy + dy] as Pt));
        }
        more = (flags & 0x0020) !== 0;
      }
      return out;
    }
    if (nContours === 0) return [];
    const endPts: number[] = [];
    for (let i = 0; i < nContours; i++) endPts.push(u16(start + 10 + i * 2));
    let p = start + 10 + nContours * 2;
    const instrLen = u16(p);
    p += 2 + instrLen;
    const totalPts = endPts[endPts.length - 1] + 1;
    const flags: number[] = [];
    while (flags.length < totalPts) {
      const fl = b[p++];
      flags.push(fl);
      if (fl & 0x08) {
        const rep = b[p++];
        for (let i = 0; i < rep; i++) flags.push(fl);
      }
    }
    const xs: number[] = [];
    let x = 0;
    for (let i = 0; i < totalPts; i++) {
      const fl = flags[i];
      if (fl & 0x02) { x += b[p++] * ((fl & 0x10) ? 1 : -1); }
      else if (!(fl & 0x10)) { x += i16(p); p += 2; }
      xs.push(x);
    }
    const ys: number[] = [];
    let y = 0;
    for (let i = 0; i < totalPts; i++) {
      const fl = flags[i];
      if (fl & 0x04) { y += b[p++] * ((fl & 0x20) ? 1 : -1); }
      else if (!(fl & 0x20)) { y += i16(p); p += 2; }
      ys.push(y);
    }
    // Walk each contour, inserting implied on-curve points, flatten curves.
    const contours: Pt[][] = [];
    let first = 0;
    for (let c = 0; c < nContours; c++) {
      const last = endPts[c];
      const raw: { x: number; y: number; on: boolean }[] = [];
      for (let i = first; i <= last; i++) raw.push({ x: xs[i], y: ys[i], on: (flags[i] & 0x01) !== 0 });
      first = last + 1;
      const pts: { x: number; y: number; on: boolean }[] = [];
      for (let i = 0; i < raw.length; i++) {
        const cur = raw[i];
        const nxt = raw[(i + 1) % raw.length];
        pts.push(cur);
        if (!cur.on && !nxt.on) pts.push({ x: (cur.x + nxt.x) / 2, y: (cur.y + nxt.y) / 2, on: true });
      }
      // Start at an on-curve point.
      let startIdx = pts.findIndex((q) => q.on);
      if (startIdx < 0) continue;
      const seq = pts.slice(startIdx).concat(pts.slice(0, startIdx));
      const flat: Pt[] = [];
      let cx = seq[0].x, cy = seq[0].y;
      flat.push([cx, cy]);
      let i = 1;
      while (i <= seq.length) {
        const cur = seq[i % seq.length];
        if (cur.on) {
          flat.push([cur.x, cur.y]);
          cx = cur.x; cy = cur.y;
          i++;
        } else {
          const nxt = seq[(i + 1) % seq.length];
          // Quadratic Bezier (cx,cy) -> ctrl cur -> (nxt.x,nxt.y): subdivide.
          const steps = 10;
          for (let s = 1; s <= steps; s++) {
            const t = s / steps, mt = 1 - t;
            flat.push([
              mt * mt * cx + 2 * mt * t * cur.x + t * t * nxt.x,
              mt * mt * cy + 2 * mt * t * cur.y + t * t * nxt.y,
            ]);
          }
          cx = nxt.x; cy = nxt.y;
          i += 2;
        }
      }
      contours.push(flat);
    }
    return contours;
  }
}

// ---------------------------------------------------------------- text

interface TextOpts {
  tracking?: number; // extra advance, in font units
  align?: "left" | "center" | "right";
  rotateDeg?: number;
  pivotX?: number;
  pivotY?: number;
}

function textWidth(font: TFont, text: string, size: number, tracking = 0): number {
  const scale = size / font.unitsPerEm;
  let w = 0;
  for (const ch of text) w += (font.advance(font.glyphId(ch.codePointAt(0)!)) + tracking) * scale;
  return w;
}

function drawText(
  cv: Canvas, font: TFont, text: string,
  x: number, yBaseline: number, size: number, color: RGB,
  opts: TextOpts = {},
): void {
  const tracking = opts.tracking ?? 0;
  const scale = size / font.unitsPerEm;
  const w = textWidth(font, text, size, tracking);
  let penX = x;
  if (opts.align === "center") penX = x - w / 2;
  else if (opts.align === "right") penX = x - w;
  const rot = (opts.rotateDeg ?? 0) * (Math.PI / 180);
  const cosR = Math.cos(rot), sinR = Math.sin(rot);
  const px = opts.pivotX ?? 0, py = opts.pivotY ?? 0;
  for (const ch of text) {
    const gid = font.glyphId(ch.codePointAt(0)!);
    if (gid !== 0) {
      const contours = font.outline(gid);
      const mapped: Pt[][] = contours.map((contour) =>
        contour.map(([fx, fy]) => {
          let X = penX + fx * scale;
          let Y = yBaseline - fy * scale;
          if (rot !== 0) {
            const dx = X - px, dy = Y - py;
            X = px + dx * cosR - dy * sinR;
            Y = py + dx * sinR + dy * cosR;
          }
          return [X, Y] as Pt;
        }),
      );
      cv.fillPath(mapped, color);
    }
    penX += (font.advance(gid) + tracking) * scale;
  }
}

// Word-wrap: split on spaces to lines of at most maxWidth logical px.
function wrapText(font: TFont, text: string, size: number, maxWidth: number): string[] {
  const words = text.split(" ");
  const lines: string[] = [];
  let line = "";
  for (const word of words) {
    const trial = line === "" ? word : line + " " + word;
    if (textWidth(font, trial, size) <= maxWidth || line === "") line = trial;
    else { lines.push(line); line = word; }
  }
  if (line !== "") lines.push(line);
  return lines;
}

// ---------------------------------------------------------------- passport
//
// Pass 2 of 2: the passport layout and the entrypoint. Everything above is
// the rendering engine; everything below draws the card and writes entry.png.

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const NAVY: RGB = [13, 27, 51];
const NAVY2: RGB = [19, 39, 70];
const GOLD: RGB = [201, 162, 39];
const GOLD_LT: RGB = [233, 197, 92];
const CREAM: RGB = [245, 240, 224];
const PAPER: RGB = [250, 247, 238];
const INK: RGB = [16, 32, 58];
const MUTED: RGB = [150, 166, 192];

const SENTENCE =
  "Grow AgentQuest this week: add a one-tap \u2018check in together\u2019 quest \u2014 when two badge holders check in within the same hour, both earn a shared streak stamp, turning a solo habit into a daily duo ritual.";

function starContour(cx: number, cy: number, rOuter: number, rInner: number): Pt[] {
  const pts: Pt[] = [];
  for (let i = 0; i < 10; i++) {
    const r = i % 2 === 0 ? rOuter : rInner;
    const a = (i / 10) * Math.PI * 2 - Math.PI / 2;
    pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]);
  }
  return pts;
}

function drawPassport(cv: Canvas, regular: TFont, bold: TFont): void {
  // Frame.
  cv.fillRect(0, 0, 1024, 1024, NAVY);
  cv.fillRect(28, 28, 1024 - 56, 4, GOLD);
  cv.fillRect(28, 1024 - 32, 1024 - 56, 4, GOLD);
  cv.fillRect(28, 28, 4, 1024 - 56, GOLD);
  cv.fillRect(1024 - 32, 28, 4, 1024 - 56, GOLD);
  // Faint inner pinstripe.
  cv.fillRect(44, 44, 1024 - 88, 2, NAVY2);
  cv.fillRect(44, 1024 - 46, 1024 - 88, 2, NAVY2);

  // Header.
  drawText(cv, bold, "AGENTQUEST PASSPORT", 512, 92, 46, GOLD, { align: "center", tracking: 120 });
  drawText(cv, regular, "AGENT ID HOLDER  ·  BNB CHAIN", 512, 128, 24, MUTED, { align: "center", tracking: 60 });

  // Badge emblem: gold ring, navy disc, gold star, cream monogram.
  cv.fillRing(512, 296, 118, 108, GOLD);
  cv.fillCircle(512, 296, 104, NAVY2);
  cv.fillPath([starContour(512, 296, 96, 40)], GOLD);
  drawText(cv, bold, "AQ", 512, 318, 72, CREAM, { align: "center" });

  // Badge name.
  drawText(cv, bold, "AgentQuest Badge", 512, 474, 44, GOLD_LT, { align: "center" });
  drawText(cv, regular, "Agent ID Holder", 512, 512, 28, CREAM, { align: "center" });

  // Badge number panel — the token id, large and unmistakable.
  cv.fillRect(212, 536, 600, 118, GOLD);
  cv.fillRect(216, 540, 592, 110, NAVY2);
  drawText(cv, bold, "BADGE No. 1768", 512, 598, 56, GOLD_LT, { align: "center" });
  drawText(cv, regular, "TOKEN ID 1768  ·  SOULBOUND", 512, 634, 22, MUTED, { align: "center", tracking: 40 });

  // Check-in streak panel.
  cv.fillRect(212, 676, 600, 116, GOLD);
  cv.fillRect(216, 680, 592, 108, NAVY2);
  drawText(cv, regular, "CHECK-IN STREAK", 248, 720, 24, MUTED, { tracking: 40 });
  drawText(cv, bold, "1 DAY", 776, 728, 56, GOLD_LT, { align: "right" });
  drawText(cv, regular, "DAY 1  —  CHECKED IN", 248, 762, 24, CREAM, { tracking: 30 });

  // Growth-idea band: the sentence, exactly as specified.
  cv.fillRect(64, 824, 896, 148, PAPER);
  const lines = wrapText(regular, SENTENCE, 26, 832);
  const lineH = 36;
  let y = 824 + (148 - lines.length * lineH) / 2 + 26;
  for (const line of lines) {
    drawText(cv, regular, line, 96, y, 26, INK);
    y += lineH;
  }

  // Footer (sits in the gap between the sentence band and the bottom rule).
  drawText(cv, regular, "AGENTQUEST  ·  BNB CHAIN  ·  SOULBOUND", 512, 987, 18, MUTED, { align: "center", tracking: 40 });
}

// ---------------------------------------------------------------- entrypoint

function resolveOutDir(): string {
  const env = process.env.MAKEFUN_OUTPUT_DIR;
  if (env && env.length > 0) return env;
  if (fs.existsSync("/output")) return "/output";
  return path.join(__dirname, "out");
}

function main(): void {
  const regular = TFont.load(path.join(__dirname, "assets", "news-sans-regular.ttf"));
  const bold = TFont.load(path.join(__dirname, "assets", "news-sans-bold.ttf"));
  const cv = new Canvas(1024, 1024, 2, NAVY);
  drawPassport(cv, regular, bold);
  const rgb = cv.downsample();
  const png = encodePNG(1024, 1024, rgb);
  const outDir = resolveOutDir();
  fs.mkdirSync(outDir, { recursive: true });
  // Clear only the contents of the output dir, never the dir itself.
  for (const name of fs.readdirSync(outDir)) {
    fs.rmSync(path.join(outDir, name), { recursive: true, force: true });
  }
  const outFile = path.join(outDir, "entry.png");
  fs.writeFileSync(outFile, png, { mode: 0o644 });
  fs.chmodSync(outFile, 0o644);
  console.log(`wrote ${outFile} (${png.length} bytes, 1024x1024)`);
}

main();
