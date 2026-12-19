from PIL import Image, ImageDraw, ImageFont

W, H = 1200, 630
BG = (255, 248, 240)
INK = (43, 33, 24)
MUTED = (95, 75, 56)
ACCENT = (179, 64, 30)
ACCENT_DARK = (140, 47, 18)
CREAM_CARD = (255, 253, 249)
PEACH = (255, 227, 194)
BORDER = (227, 205, 178)

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img, "RGBA")

BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"

def font(path, size):
    return ImageFont.truetype(path, size)

# soft peach circles, top right
d.ellipse([880, -220, 1330, 230], fill=PEACH + (160,))
d.ellipse([990, -120, 1290, 180], fill=(255, 201, 138, 120))

# paw print, top right
def paw(cx, cy, s, color):
    d.ellipse([cx - 52*s, cy - 18*s, cx + 52*s, cy + 62*s], fill=color)  # pad
    for dx, dy, r in [(-62, -42, 20), (-22, -66, 22), (22, -66, 22), (62, -42, 20)]:
        d.ellipse([cx + (dx-r)*s, cy + (dy-r)*s, cx + (dx+r)*s, cy + (dy+r)*s], fill=color)

paw(1045, 128, 1.15, ACCENT + (235,))

x = 72
# eyebrow pill
label = "PETFINDER.MY  ·  AI FUR GOOD"
f = font(BOLD, 21)
tw = d.textlength(label, font=f)
d.rounded_rectangle([x, 64, x + tw + 40, 112], radius=24, fill=ACCENT)
d.text((x + 20, 76), label, font=f, fill=(255, 255, 255))

d.text((x, 140), "Sponsor-a-Stay", font=font(BOLD, 84), fill=INK)
d.text((x, 240), "Fund the wait, not just the wish.", font=font(BOLD, 37), fill=ACCENT_DARK)
d.multiline_text(
    (x, 300),
    "Predicts which shelter pets will wait longest,\nprices their care, and turns it into small,\nclear sponsor packages.",
    font=font(REG, 28), fill=MUTED, spacing=8,
)

# three steps
steps = ["1  Pet details", "2  Risk & cost", "3  Sponsor package"]
sx = x
f = font(BOLD, 23)
for s in steps:
    tw = d.textlength(s, font=f)
    d.rounded_rectangle([sx, 448, sx + tw + 36, 500], radius=26, fill=CREAM_CARD, outline=BORDER, width=2)
    d.text((sx + 18, 461), s, font=f, fill=INK)
    sx += tw + 36 + 16

# stats strip
d.rounded_rectangle([x, 528, W - x, 586], radius=18, fill=INK)
stats = "AUC 0.704 test · 0.687 grouped CV   ·   14,993 listings   ·   RM0 inference   ·   Works offline"
f = font(BOLD, 24)
tw = d.textlength(stats, font=f)
d.text(((W - tw) / 2, 543), stats, font=f, fill=(255, 248, 240))

img.save("/home/hatch/workspace/proactivity/sponsor-a-stay-cover/cover.png")
print("saved")
