import math
import sys

import cairocffi as cairo
import cv2
import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]
img = cv2.imread(SRC, cv2.IMREAD_COLOR)
H, W = img.shape[:2]

# card quad in source (TL, TR, BR, BL)
quad = np.float32([[317.5, 425], [475, 306], [482.5, 467.5], [324, 595]])
ring_c = (401, 575)

# 1) erase old card + ring
mask = np.zeros((H, W), np.uint8)
c = quad.mean(0)
grow = (quad - c) * 1.10 + c
cv2.fillPoly(mask, [grow.astype(np.int32)], 255)
cv2.ellipse(mask, ring_c, (18, 24), 0, 0, 360, 255, -1)
mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
clean = cv2.inpaint(img, mask, 9, cv2.INPAINT_TELEA)
soft = cv2.GaussianBlur(clean, (0, 0), 14)
m3 = cv2.GaussianBlur(mask, (0, 0), 6)[..., None] / 255.0
clean = (clean * (1 - m3) + soft * m3).astype(np.uint8)

# 2) render our HUD card
CW, CH = 600, 520
surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, CW, CH)
ctx = cairo.Context(surf)

def rrect(x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()

def text(s, x, y, size, rgba, weight=cairo.FONT_WEIGHT_NORMAL, family="Inter"):
    ctx.select_font_face(family, cairo.FONT_SLANT_NORMAL, weight)
    ctx.set_font_size(size)
    ctx.set_source_rgba(*rgba)
    ctx.move_to(x, y)
    ctx.show_text(s)

# glass body
g = cairo.LinearGradient(0, 0, CW, CH)
g.add_color_stop_rgba(0, 0.30, 0.22, 0.48, 0.80)
g.add_color_stop_rgba(0.55, 0.14, 0.18, 0.32, 0.78)
g.add_color_stop_rgba(1, 0.10, 0.20, 0.30, 0.74)
rrect(6, 6, CW - 12, CH - 12, 44); ctx.set_source(g); ctx.fill_preserve()
edge = cairo.LinearGradient(0, 0, CW, 0)
edge.add_color_stop_rgba(0, 0.85, 0.55, 1.0, 0.55)
edge.add_color_stop_rgba(1, 0.45, 0.85, 1.0, 0.35)
ctx.set_source(edge); ctx.set_line_width(3); ctx.stroke()

# header
ctx.set_source_rgba(0.96, 0.66, 0.15, 1); ctx.arc(52, 58, 9, 0, 2 * math.pi); ctx.fill()
ctx.set_source_rgba(0.96, 0.66, 0.15, 0.35); ctx.arc(52, 58, 16, 0, 2 * math.pi); ctx.set_line_width(3); ctx.stroke()
text("TELLTALE", 78, 70, 34, (1, 1, 1, 0.97), cairo.FONT_WEIGHT_BOLD)
rrect(400, 34, 162, 42, 21); ctx.set_source_rgba(1, 1, 1, 0.12); ctx.fill()
text("ASTRA 6.3", 420, 63, 21, (0.85, 0.80, 1, 0.95), cairo.FONT_WEIGHT_BOLD)
text("LIVE  ·  CONSENT ✓", 44, 116, 24, (0.82, 0.86, 0.95, 0.85), cairo.FONT_WEIGHT_BOLD)

# bars
rows = [("FACE", 0.71, (0.82, 0.66, 1.0)), ("VOICE", 0.58, (0.47, 0.75, 1.0)), ("GESTURE", 0.34, (0.49, 0.91, 0.53))]
y = 162
for name, v, col in rows:
    text(name, 44, y + 16, 23, (0.9, 0.92, 1, 0.85), cairo.FONT_WEIGHT_BOLD)
    rrect(190, y, 360, 20, 10); ctx.set_source_rgba(1, 1, 1, 0.12); ctx.fill()
    rrect(190, y, 360 * v, 20, 10); ctx.set_source_rgba(*col, 0.95); ctx.fill()
    y += 44

# score
text("0.62", 44, 380, 96, (1, 1, 1, 0.98), cairo.FONT_WEIGHT_BOLD)
text("cue score", 290, 326, 28, (0.9, 0.9, 1, 0.8))

rrect(290, 340, 170, 42, 21); ctx.set_source_rgba(0.96, 0.66, 0.15, 0.22); ctx.fill()
text("moderate", 310, 369, 26, (1, 0.8, 0.45, 1), cairo.FONT_WEIGHT_BOLD)

# divider + evidence
ctx.set_source_rgba(1, 1, 1, 0.14); ctx.rectangle(44, 410, CW - 88, 2); ctx.fill()
text("lip press · long pause", 44, 462, 30, (0.95, 0.96, 1, 0.92), cairo.FONT_WEIGHT_BOLD)

surf.flush()
buf = np.frombuffer(surf.get_data(), np.uint8).reshape(CH, CW, 4).astype(np.float32)
# cairo is premultiplied BGRA
card_bgr = buf[..., :3]
alpha = buf[..., 3:4] / 255.0
card_bgr = np.where(alpha > 0, card_bgr / np.maximum(alpha, 1e-6), 0)

src_q = np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]])
M = cv2.getPerspectiveTransform(src_q, quad)
warp_c = cv2.warpPerspective(card_bgr, M, (W, H), flags=cv2.INTER_AREA)
warp_a = cv2.warpPerspective(alpha, M, (W, H), flags=cv2.INTER_AREA)[..., None]
# match the soft optical look of the render
warp_c = cv2.GaussianBlur(warp_c, (0, 0), 0.6)
warp_a = cv2.GaussianBlur(warp_a, (0, 0), 0.6)[..., None] if warp_a.ndim == 2 else cv2.GaussianBlur(warp_a, (0, 0), 0.6)[..., None]
out = clean.astype(np.float32) * (1 - warp_a) + warp_c * warp_a
# faint glow
glow = cv2.GaussianBlur(warp_c * warp_a, (0, 0), 10) * 0.25
out = np.clip(out + glow, 0, 255).astype(np.uint8)

# 3) Astra listening ring where the old assistant ring was
ov = out.copy()
cv2.ellipse(ov, ring_c, (9, 12), -15, 0, 360, (40, 170, 245), 3, cv2.LINE_AA)
cv2.ellipse(ov, ring_c, (9, 12), -15, 200, 320, (255, 160, 200), 3, cv2.LINE_AA)
out = cv2.addWeighted(ov, 0.85, out, 0.15, 0)
cv2.imwrite(OUT, out, [cv2.IMWRITE_JPEG_QUALITY, 90])
print("ok", out.shape)
