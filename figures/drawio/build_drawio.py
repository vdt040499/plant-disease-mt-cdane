"""Build an editable draw.io version of the FBR + CDAN+E + Mean Teacher figure.

Layout: panel (a) FBR is a left-hand column whose output (the background-
augmented source image x~_s) feeds straight into the source branch of panel (b).
Boxes, text, arrows and equations are native draw.io shapes (math is rendered by
draw.io's MathJax, `math=1`). Photos, masks and network glyphs are cropped from
figures/drawio/source_atlas.png and embedded as base64, so the .drawio file is
self-contained.

The hand-edited master is `pipeline-fbr-cdane-mt.drawio` (mirrors the draw.io page on Drive).
This script only regenerates a starting point, `pipeline-fbr-cdane-mt.draft.drawio`, so a re-run
can never overwrite manual edits.

Run:  python figures/drawio/build_drawio.py
"""
import base64
import io
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SRC = HERE / "source_atlas.png"          # the original AI-drawn figure the crops come from
OUT = HERE / "pipeline-fbr-cdane-mt.draft.drawio"   # never the hand-edited master (see docstring)

img = Image.open(SRC).convert("RGB")
# erase the stray arrow stub the original PNG leaves next to the source-image stack
_bg = img.getpixel((172, 556))
for _x in range(164, 192):
    for _y in range(571, 577):
        img.putpixel((_x, _y), _bg)
cells: list[str] = []
_n = [1]

S_BG = img.getpixel((560, 575))     # student panel fill
T_BG = img.getpixel((545, 868))     # teacher panel fill
W_BG = (255, 255, 255)

# palette
INK = "#1f2933"
BLUE_F, BLUE_S = "#e6f0fb", "#5b8dc9"
ORG_F, ORG_S = "#fdeedc", "#e8944a"
GRN_F, GRN_S = "#e8f4e0", "#6aa84f"
YEL_F, YEL_S = "#fff4cc", "#d6b656"
PUR_F, PUR_S = "#f1e8fa", "#8e63c8"
PNK_F, PNK_S = "#fbe3ec", "#c2185b"
RED, ORG = "#d32f2f", "#e08a2e"
PANEL_F, PANEL_S = "#f8fafc", "#c3cdd9"


def nid() -> str:
    _n[0] += 1
    return f"c{_n[0]}"


def vertex(x, y, w, h, value="", style=""):
    i = nid()
    cells.append(
        f'<mxCell id="{i}" value="{escape(value, {chr(34): "&quot;"})}" style="{style}" '
        f'vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" '
        f'as="geometry"/></mxCell>'
    )
    return i


def _is_red(p):
    r, g, b = p
    return r > 150 and g < 135 and b < 135 and r - g > 60


def strip_red(c, bg):
    """Paint out red arrow/dash fragments the original PNG leaves near a glyph."""
    px = c.load()
    hit = {(i, j) for i in range(c.width) for j in range(c.height) if _is_red(px[i, j])}
    near = set(hit)
    for i, j in hit:
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if 0 <= a < c.width and 0 <= b < c.height:
                    r, g, bl = px[a, b]
                    if r - g > 30 and r > bl + 15:
                        near.add((a, b))
    for i, j in near:
        px[i, j] = bg
    return c


def _drop_dark(c):
    """Whiten near-black pixels (stray connector strokes) while keeping the blue icon."""
    px = c.load()
    for i in range(c.width):
        for j in range(c.height):
            p = px[i, j]
            if max(p) - min(p) < 50 and max(p) < 215:          # grey/black, not the blue tag
                px[i, j] = (255, 255, 255)
    return c


def _clean_leaf(c):
    """Replace the red prompt line right of the centre dot with the pixels above it."""
    px = c.load()
    for i in range(104 - 22, c.width):          # dot sits at source x=95; line starts ~x=104
        for j in range(c.height):
            r, g, b = px[i, j]
            if (r - g > 14 and r > b + 8) and 64 <= j <= 84:         # red line + pink halo band (crop rows)
                k = j
                while k > 0 and (px[i, k][0] - px[i, k][1] > 14 and px[i, k][0] > px[i, k][2] + 8):
                    k -= 1
                px[i, j] = px[i, max(k - 4, 0)]
    return c


def knock_out(c, tol=30):
    """Make the flat background connected to the crop border transparent.

    Anything enclosed by the drawing (white inside the f / g boxes, gaps between
    neurons) is left alone, so only the rectangle around the glyph disappears.
    """
    c = c.convert("RGBA")
    w, h = c.size
    px = c.load()
    ring = [px[i, j][:3] for i in range(w) for j in (0, h - 1)] + \
           [px[i, j][:3] for j in range(h) for i in (0, w - 1)]
    ref = tuple(sorted(ch)[len(ch) // 2] for ch in zip(*ring))       # median border colour

    def near(p):
        return max(abs(p[0] - ref[0]), abs(p[1] - ref[1]), abs(p[2] - ref[2])) <= tol

    seen = set()
    stack = [(i, j) for i in range(w) for j in (0, h - 1)] + [(i, j) for j in range(h) for i in (0, w - 1)]
    while stack:
        i, j = stack.pop()
        if (i, j) in seen or not (0 <= i < w and 0 <= j < h) or not near(px[i, j]):
            continue
        seen.add((i, j))
        stack += [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
    for i, j in seen:
        px[i, j] = (ref[0], ref[1], ref[2], 0)
    return c


def _clean_xs(c):
    """Lab-leaf card without the SAM prompt marker: x_s is the same image, just not annotated."""
    px = c.load()
    w, h = c.size
    for i in range(76, w):                                   # red line right of the dot
        for j in range(40, 72):
            r, g, b = px[i, j]
            if r - g > 14 and r > b + 8:
                k = j
                while k > 0 and px[i, k][0] - px[i, k][1] > 14 and px[i, k][0] > px[i, k][2] + 8:
                    k -= 1
                px[i, j] = px[i, max(k - 4, 0)]
    cx, cy = 73, 58                                          # dot + white ring (source 97,134)
    for i in range(cx - 10, cx + 11):
        for j in range(cy - 10, cy + 11):
            if (i - cx) ** 2 + (j - cy) ** 2 <= 100:
                px[i, j] = px[i, j - 18]
    return c


def paint(c, rect, bg):
    """Fill rect (x0, y0, x1, y1), in source-PNG coordinates relative to the crop origin."""
    ImageDraw.Draw(c).rectangle(rect, fill=bg)
    return c


def crop(box, x, y, w, h, clean=None):
    """Embed crop `box` of the source PNG, drawn at (x, y) with size w x h.

    `clean`, if given, receives the cropped PIL image and returns it cleaned.
    """
    buf = io.BytesIO()
    c = img.crop(box)
    if clean:
        c = clean(c)
    c.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return vertex(x, y, w, h, "", f"shape=image;imageAspect=0;image=data:image/png,{b64};")


def text(x, y, w, h, value, size=13, color=INK, bold=False, align="center", italic=False):
    st = (f"text;html=1;align={align};verticalAlign=middle;whiteSpace=wrap;fontFamily=Helvetica;"
          f"fontSize={size};fontColor={color};fontStyle={(1 if bold else 0) | (2 if italic else 0)};"
          "spacing=0;")
    return vertex(x, y, w, h, value, st)


def box(x, y, w, h, value="", fill="#ffffff", stroke=INK, size=13, bold=False,
        valign="middle", sw=1.5, arc=8, dashed=False):
    st = (f"rounded=1;arcSize={arc};whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
          f"strokeWidth={sw};fontFamily=Helvetica;fontSize={size};fontColor={INK};"
          f"fontStyle={1 if bold else 0};verticalAlign={valign};{'dashed=1;' if dashed else ''}")
    return vertex(x, y, w, h, value, st)


def circle(cx, cy, r, value, size=26):
    st = (f"ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=#ffffff;strokeColor={INK};"
          f"strokeWidth=1.8;fontSize={size};fontColor={INK};")
    return vertex(cx - r, cy - r, 2 * r, 2 * r, value, st)


def dot(cx, cy, r=3):
    return vertex(cx - r, cy - r, 2 * r, 2 * r, "",
                  f"ellipse;fillColor={INK};strokeColor={INK};")


KIND = {
    "fwd": f"endArrow=block;endFill=1;endSize=6;strokeColor={INK};strokeWidth=1.8;",
    "bold": f"endArrow=block;endFill=1;endSize=8;strokeColor={INK};strokeWidth=3;",
    "thin": f"endArrow=block;endFill=1;endSize=5;strokeColor={INK};strokeWidth=1.2;",
    "line": f"endArrow=none;strokeColor={INK};strokeWidth=1.8;",
    "back": f"endArrow=block;endFill=1;endSize=6;dashed=1;dashPattern=6 4;strokeColor={RED};strokeWidth=1.6;",
    "ema": f"endArrow=block;endFill=1;endSize=6;dashed=1;dashPattern=6 4;strokeColor={ORG};strokeWidth=1.8;",
    "link": "endArrow=block;endFill=1;endSize=5;dashed=1;dashPattern=4 3;strokeColor=#7b8794;strokeWidth=1.4;",
    "prompt": f"endArrow=block;endFill=1;endSize=6;strokeColor={RED};strokeWidth=1.5;",
}


def arrow(points, kind="fwd"):
    (sx, sy), (tx, ty) = points[0], points[-1]
    mids = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in points[1:-1])
    arr = f'<Array as="points">{mids}</Array>' if mids else ""
    cells.append(
        f'<mxCell id="{nid()}" style="edgeStyle=none;html=1;rounded=0;{KIND[kind]}" edge="1" '
        f'parent="1"><mxGeometry relative="1" as="geometry">'
        f'<mxPoint x="{sx}" y="{sy}" as="sourcePoint"/><mxPoint x="{tx}" y="{ty}" as="targetPoint"/>'
        f"{arr}</mxGeometry></mxCell>"
    )


def panel(x, y, w, h):
    box(x, y, w, h, fill=PANEL_F, stroke=PANEL_S, sw=1.2, arc=2)


# ═════════════════════════ Panel (a): FBR ═════════════════════════
panel(10, 10, 560, 870)
text(26, 18, 520, 50, "(a) Field-adaptive Background<br>Recomposition (FBR)", 19, bold=True, align="left")

# row 1 – lab leaf -> SAM -> rough mask
crop((22, 57, 168, 190), 40, 92, 102, 93, _clean_leaf)
text(28, 188, 124, 20, "lab leaf images", 13)
text(146, 166, 88, 34, "center point<br>prompt", 12, color=RED)

box(235, 75, 200, 152, fill=BLUE_F, stroke=BLUE_S, sw=1.5)
text(235, 79, 200, 24, "SAM", 16, bold=True, color="#2b5ea7")
for i, name in enumerate(["image encoder", "prompt encoder", "mask decoder"]):
    box(252, 108 + 40 * i, 166, 30, name, fill="#cfe2f5", stroke=BLUE_S, size=13)
arrow([(335, 138), (335, 148)], "thin")
arrow([(335, 178), (335, 188)], "thin")
arrow([(141, 125), (250, 123)])                 # leaf -> image encoder
arrow([(91, 145), (250, 163)], "prompt")        # center point -> prompt encoder
arrow([(437, 150), (470, 150)])

crop((515, 88, 610, 190), 472, 106, 80, 86)
text(462, 194, 100, 20, "rough mask", 13)

# row 2 – morphological refinement
box(30, 258, 520, 150, "", fill=YEL_F, stroke=YEL_S, sw=1.5)
text(30, 262, 520, 22, "Morphological refinement", 15, bold=True)
for cx, name in [(140, "dilation"), (290, "erosion"), (440, "Gaussian blur")]:
    text(cx - 55, 286, 110, 18, name, 12)
for x, box_ in [(100, (675, 117, 752, 203)), (250, (786, 117, 863, 203)),
                (400, (896, 117, 975, 203))]:
    crop(box_, x, 306, 80, 88)
arrow([(182, 350), (248, 350)], "thin")
arrow([(332, 350), (398, 350)], "thin")
arrow([(512, 218), (512, 258)])                 # rough mask -> morph

# row 3 – refined mask
arrow([(290, 408), (290, 438)])
crop((1043, 88, 1138, 190), 252, 440, 76, 82)
text(335, 462, 120, 38, "refined mask<br>\\(M\\)", 13, align="left")

# row 4 – composite
circle(290, 600, 24, "⊕", 28)
arrow([(290, 524), (290, 574)])
crop((24, 76, 146, 190), 44, 567, 72, 67, _clean_xs)
text(30, 637, 100, 20, "source leaf \\(x_s\\)", 13)
arrow([(118, 600), (264, 600)])
# x_s is the very same image that goes through SAM: dashed link from the lab-leaf card
arrow([(40, 160), (22, 160), (22, 598), (42, 598)], "link")
vertex(-23, 373, 90, 14, "same image",
       f"text;html=1;align=center;verticalAlign=middle;whiteSpace=nowrap;fontFamily=Helvetica;"
       f"fontSize=11;fontColor=#5f6b7a;fillColor={PANEL_F};rotation=-90;spacing=0;")
text(322, 608, 245, 30, "\\(\\tilde{x}_s = M\\odot x_s + (1-M)\\odot B\\)", 15)

# row 5 – real-field backgrounds
crop((12, 330, 162, 438), 40, 712, 112, 81)
text(28, 796, 136, 20, "real-field images", 13)
arrow([(156, 752), (190, 752)])
box(192, 696, 190, 118, "", fill=GRN_F, stroke=GRN_S, sw=1.5)
text(192, 699, 190, 20, "Random crop &amp; rotation", 13, bold=True)
crop((288, 335, 365, 422), 202, 730, 52, 58)
crop((385, 335, 485, 435), 290, 727, 64, 64)
arrow([(384, 752), (410, 752)])
for k, bx in enumerate([(555, 342, 630, 414), (637, 342, 710, 414), (718, 342, 786, 414)]):
    crop(bx, 412 + 46 * k, 732, 42, 42)
text(404, 778, 150, 22, "backgrounds \\(B\\)", 13)
arrow([(482, 728), (482, 668), (290, 668), (290, 626)])   # B -> composite (bottom port)


# ═════════════════════ Panel (b): CDAN+E + Mean Teacher ═════════════════════
panel(585, 10, 1145, 870)
text(602, 18, 520, 34, "(b) CDAN+E + Mean Teacher", 19, bold=True, align="left")

# legend
box(1505, 24, 205, 96, "", fill="#ffffff", stroke="#aab4c0", sw=1)
arrow([(1519, 46), (1559, 46)])
text(1569, 36, 130, 20, "forward pass", 13, align="left")
arrow([(1519, 72), (1559, 72)], "back")
text(1569, 62, 130, 20, "backpropagation", 13, align="left")
arrow([(1519, 98), (1559, 98)], "ema")
text(1569, 88, 130, 20, "EMA update", 13, align="left")

# notation box (symbols not otherwise explained in the figure)
_NOTATION = [
    ("\\(\\Phi\\)", "feature extractor"), ("\\(G\\)", "label classifier"),
    ("\\(f\\)", "feature vector, \\(f=\\Phi(x)\\)"), ("\\(g\\)", "class probabilities, \\(g=G(f)\\)"),
    ("\\(D\\)", "domain discriminator"), ("GRL", "gradient reversal layer"),
    ("\\(\\lambda\\)", "GRL coefficient"), ("\\(\\theta,\\theta'\\)", "student / teacher weights"),
    ("\\(\\alpha\\)", "EMA decay rate"), ("\\(w(t)\\)", "consistency ramp-up weight"),
    ("\\(\\eta\\)", "learning rate"), ("\\(\\odot\\)", "element-wise product"),
]
_td = 'style="padding:0 10px 0 0;vertical-align:top;white-space:nowrap"'
vertex(1505, 128, 205, 210,
       '<div style="text-align:left;padding-bottom:3px"><b style="font-size:12px">Notation</b></div>'
       '<table style="border-collapse:collapse;font-size:11px;line-height:1.3;text-align:left">'
       + "".join(f'<tr><td {_td}>{a}</td><td style="padding:0;vertical-align:top">{b}</td></tr>'
                 for a, b in _NOTATION) + "</table>",
       "rounded=1;arcSize=5;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#aab4c0;strokeWidth=1;"
       "fontFamily=Helvetica;fontSize=11;fontColor=#1f2933;align=left;verticalAlign=top;"
       "spacingLeft=11;spacingTop=7;spacingRight=6;")

# inputs: one target image, two independent random augmentations -> two branches
crop((12, 715, 144, 808), 600, 321, 110, 78)
text(714, 349, 136, 22, "target images \\(x_t\\)", 13)
box(732, 185, 90, 40, "augmentation<br>1", fill=GRN_F, stroke=GRN_S, size=13)
arrow([(655, 319), (655, 205), (730, 205)])             # branch 1 -> teacher
arrow([(824, 205), (878, 205)])
box(732, 495, 90, 40, "augmentation<br>2", fill=GRN_F, stroke=GRN_S, size=13)
arrow([(655, 401), (655, 515), (730, 515)])             # branch 2 -> student
arrow([(824, 515), (878, 515)])

crop((14, 535, 182, 630), 620, 562, 134, 76)
text(598, 642, 180, 44, "FBR-augmented source<br>images \\(\\tilde{x}_s\\) + labels \\(y_s\\)", 13)
arrow([(756, 600), (878, 600)])
arrow([(316, 600), (618, 600)], "bold")                  # bridge: FBR output -> source branch

# teacher
box(880, 108, 380, 184, "", fill=ORG_F, stroke=ORG_S, sw=1.5)
text(880, 112, 380, 24, "teacher", 16, bold=True)
crop((404, 845, 534, 948), 897, 158, 117, 93,
     lambda c: knock_out(paint(paint(c, (0, 0, 27, 7), T_BG), (74, 0, 104, 21), T_BG)))
text(940, 134, 40, 22, "\\(\\Phi'\\)", 15)
crop((581, 869, 606, 942), 1052, 172, 22, 66, knock_out)
text(1047, 146, 32, 22, "\\(f'\\)", 15)
crop((653, 861, 722, 941), 1103, 169, 62, 72, knock_out)
text(1112, 142, 42, 22, "\\(G'\\)", 15)
crop((770, 868, 796, 944), 1196, 171, 23, 68, knock_out)
text(1191, 146, 32, 22, "\\(g'\\)", 15)
arrow([(1023, 205), (1049, 205)])
arrow([(1076, 205), (1100, 205)])
arrow([(1167, 205), (1193, 205)])

# student
box(880, 470, 380, 200, "", fill=BLUE_F, stroke=BLUE_S, sw=1.5)
text(880, 473, 380, 24, "student", 16, bold=True)
crop((404, 535, 542, 637), 897, 544, 117, 87,
     lambda c: knock_out(paint(paint(c, (0, 0, 27, 10), S_BG), (44, 5, 138, 12), S_BG)))
text(940, 518, 40, 22, "\\(\\Phi\\)", 15)
crop((587, 546, 613, 620), 1052, 556, 23, 67, knock_out)
text(1047, 530, 32, 22, "\\(f\\)", 15)
crop((658, 538, 724, 619), 1103, 553, 59, 73, lambda c: knock_out(paint(c, (0, 3, 3, 10), S_BG)))
text(1112, 526, 42, 22, "\\(G\\)", 15)
crop((770, 545, 796, 619), 1196, 556, 23, 67, knock_out)
text(1191, 530, 32, 22, "\\(g\\)", 15)
arrow([(1023, 590), (1049, 590)])
arrow([(1077, 590), (1100, 590)])
arrow([(1164, 590), (1193, 590)])

# EMA
arrow([(1000, 468), (1000, 294)], "ema")
text(1008, 328, 232, 50, "EMA update<br>\\(\\theta'\\leftarrow\\alpha\\theta'+(1-\\alpha)\\theta\\)", 12, color=ORG)

# ── loss column: three equal, aligned boxes ────────────────────────────────
LX, LW, LH = 1440, 112, 70


def loss_box(cy, name, sub, fill, stroke, note=None):
    html = (f"\\(\\mathcal{{L}}_{{\\text{{{name}}}}}\\)<br>"
            f"<span style='font-size:11px'>{sub}</span>")
    if note:
        html += f"<br><span style='font-size:10px;color:#1f5fbf'>{note}</span>"
    box(LX, cy - LH // 2, LW, LH, html, fill=fill, stroke=stroke, size=18)


loss_box(393, "cons", "softmax-MSE", GRN_F, "#4f8a3c")
loss_box(590, "cls", "cross-entropy", "#ffffff", BLUE_S, "(source only)")
loss_box(785, "cdan", "adversarial", PUR_F, PUR_S)

# L_cons inputs: teacher prediction (stop-gradient) and student prediction
arrow([(1221, 205), (1496, 205), (1496, 356)])
crop((902, 861, 940, 906), 1298, 168, 24, 28)
text(1326, 173, 100, 20, "stop-gradient", 11, color="#1f5fbf", align="left")
dot(1300, 590)
arrow([(1300, 590), (1300, 412), (1438, 412)])
arrow([(1438, 374), (1245, 374), (1245, 468)], "back")   # gradient -> student

# L_cls input
arrow([(1221, 590), (1438, 590)])
arrow([(1438, 612), (1262, 612)], "back")

# sum bus -> total loss
arrow([(1554, 393), (1592, 393)], "line")
arrow([(1554, 785), (1592, 785)], "line")
arrow([(1592, 393), (1592, 785)], "line")
arrow([(1554, 590), (1592, 590)], "line")
dot(1592, 590)
text(1552, 372, 44, 18, "\\(w(t)\\)", 12)
circle(1652, 590, 28, "⊕", 26)
arrow([(1592, 590), (1622, 590)])
text(1612, 622, 80, 18, "total loss", 12)

# multilinear conditioning + entropy
circle(1135, 712, 16, "⊗", 20)
arrow([(1063, 626), (1063, 712), (1117, 712)])           # f
arrow([(1207, 626), (1207, 712), (1153, 712)])           # g
dot(1207, 712)
text(1028, 728, 102, 48, "multilinear<br>conditioning<br>\\(f\\otimes g\\)", 11)
box(1240, 684, 190, 56, "entropy conditioning<br>\\(1+e^{-H(g)}\\)", fill=YEL_F, stroke=YEL_S, size=13)
arrow([(1207, 712), (1238, 712)])
arrow([(1430, 712), (1496, 712), (1496, 748)])
text(1502, 716, 50, 16, "weight", 11, color="#9a7b1a", align="left")

# GRL -> D -> L_cdan
arrow([(1135, 728), (1135, 772), (1160, 772)])
box(1162, 758, 70, 54, "GRL", fill=PNK_F, stroke=PNK_S, size=18, bold=True)
arrow([(1234, 785), (1256, 785)])
crop((1070, 623, 1150, 712), 1258, 747, 68, 76, lambda c: knock_out(strip_red(c, W_BG)))
text(1234, 744, 24, 20, "\\(D\\)", 15)
arrow([(1328, 785), (1344, 785)])
box(1346, 762, 62, 46, "source /<br>target", fill="#ffffff", stroke=INK, size=11)
arrow([(1410, 785), (1438, 785)])
arrow([(1496, 820), (1496, 838), (1197, 838), (1197, 814)], "back")
arrow([(1162, 800), (1020, 800), (1020, 672)], "back")
text(1030, 803, 80, 20, "\\(\\times(-\\lambda)\\)", 12, color=RED)

# objective box
box(600, 735, 390, 130, "", fill="#ffffff", stroke="#c00000", sw=1.5)
text(610, 742, 370, 34, "\\(\\mathcal{L}=\\mathcal{L}_{\\text{cls}}+\\mathcal{L}_{\\text{cdan}}+w(t)\\,\\mathcal{L}_{\\text{cons}}\\)", 15)
text(610, 786, 370, 72,
     "\\(\\theta_\\Phi\\leftarrow\\theta_\\Phi-\\eta\\left(\\frac{\\partial\\mathcal{L}_{\\text{cls}}}{\\partial\\theta_\\Phi}"
     "-\\lambda\\frac{\\partial\\mathcal{L}_{\\text{cdan}}}{\\partial\\theta_\\Phi}"
     "+w(t)\\frac{\\partial\\mathcal{L}_{\\text{cons}}}{\\partial\\theta_\\Phi}\\right)\\)", 15)

xml = (
    '<mxfile host="app.diagrams.net"><diagram id="fbr-cdane-mt" name="FBR + CDAN+E + MT">'
    '<mxGraphModel dx="1745" dy="890" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
    'arrows="1" fold="1" page="1" pageScale="1" pageWidth="1745" pageHeight="890" math="1" '
    'shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
    "</root></mxGraphModel></diagram></mxfile>"
)
OUT.write_text(xml, encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {len(cells)} cells)")
