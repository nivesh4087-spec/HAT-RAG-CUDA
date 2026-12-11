"""Render the HAT-RAG comparison-table slide image.

The renderer measures and wraps every text run before drawing it.  If content
cannot fit inside its table cell at the configured minimum font size, it raises
an error instead of silently drawing outside the cell.
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


W, H = 2400, 1320
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "HAT-RAG_comparison_table.png"
FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/cambria.ttc"),
    Path("C:/Windows/Fonts/times.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
]
FONT_BOLD_CANDIDATES = [
    Path("C:/Windows/Fonts/cambriab.ttf"),
    Path("C:/Windows/Fonts/timesbd.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"),
]


def font_path(candidates):
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError("No supported serif font was found.")


REGULAR = font_path(FONT_CANDIDATES)
BOLD = font_path(FONT_BOLD_CANDIDATES)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else REGULAR, size)


img = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(img)

navy = (20, 49, 82)
light_blue = (225, 237, 247)
hat_fill = (232, 242, 250)
grid = (160, 181, 198)
dark = (25, 34, 45)
accent = (42, 103, 150)

x0, y0 = 22, 22
col_w = [390, 405, 405, 405, 729]
xs = [x0]
for width in col_w:
    xs.append(xs[-1] + width)
header_h = 150
row_heights = [185, 170, 205, 185, 180, 175]
ys = [y0, y0 + header_h]
for height in row_heights:
    ys.append(ys[-1] + height)

headers = [
    "Aspect", "Conventional /\nNaive RAG", "RAPTOR (2024)",
    "Microsoft GraphRAG", "HAT-RAG (Our Project)\n(Proposed / Integrated Design)",
]
aspects = [
    "Representation", "Retrieval", "Cross-document\nrelationships",
    "Diversity-aware\nranking", "GPU\nacceleration", "Grounded\ncitations",
]
data = [
    ["Flat chunking of documents into small text segments", "Recursive embedding, clustering and summarization into a tree structure", "Builds an entity knowledge graph with hierarchical communities", "Hierarchical Abstract Tree over multiple documents (document → section → chunk) with semantic summaries at each level"],
    ["Vector similarity search on independent chunks", "Retrieval at different abstraction levels (leaf, summary, root)", "Graph-based retrieval using entities, relationships and community summaries", "Hierarchical search over the abstract tree using semantic similarity to find relevant nodes/chunks"],
    ["Limited (treats documents independently)", "Implied through clustering (similar chunks grouped)", "Explicit entity relationships via knowledge graph", "Explicit cross-document semantic links between related chunks across different documents"],
    ["Typically returns top-k most similar chunks (may be redundant)", "Some diversity through cluster summaries", "Uses community structure for broader context", "Diversity-aware evidence ranking to reduce redundant sources and encourage wider coverage across documents"],
    ["Often CPU-based or depends on external embedding APIs", "Generally not GPU-accelerated (in standard implementations)", "Typically not focused on GPU acceleration", "NVIDIA CUDA-accelerated dense embedding generation for efficient large-scale processing"],
    ["Citations possible, but often limited to retrieved chunks", "Provides citations from relevant chunks/summaries", "Provides citations via source chunks and entities", "Source-preserving grounded answer generation with document/section/chunk citations"],
]


def bbox(text, active_font):
    left, top, right, bottom = draw.textbbox((0, 0), text, font=active_font)
    return right - left, bottom - top


def wrap(text, active_font, max_width):
    lines = []
    for paragraph in text.split("\n"):
        words, line = paragraph.split(), ""
        for word in words:
            candidate = word if not line else f"{line} {word}"
            if bbox(candidate, active_font)[0] <= max_width:
                line = candidate
            else:
                if not line:
                    raise ValueError(f"Word {word!r} cannot fit in a {max_width}px cell")
                lines.append(line)
                line = word
        if line:
            lines.append(line)
    return lines


def fitting_layout(text, box, start=29, minimum=20, bold=False):
    x1, y1, x2, y2 = box
    for size in range(start, minimum - 1, -1):
        active_font = font(size, bold=bold)
        lines = wrap(text, active_font, x2 - x1)
        line_h = bbox("Ag", active_font)[1]
        spacing = max(3, size // 6)
        height = len(lines) * line_h + (len(lines) - 1) * spacing
        if height <= y2 - y1:
            return lines, active_font, line_h, spacing, height
    raise ValueError(f"Text does not fit inside its table cell: {text!r}")


def draw_cell(text, box, bold=False):
    x1, y1, x2, y2 = box
    lines, active_font, line_h, spacing, total_h = fitting_layout(text, box, bold=bold)
    y = y1 + (y2 - y1 - total_h) / 2
    for line in lines:
        draw.text((x1, y), line, font=active_font, fill=dark)
        y += line_h + spacing


def draw_centered(text, box, active_font):
    x1, y1, x2, y2 = box
    lines = text.split("\n")
    heights = [bbox(line, active_font)[1] for line in lines]
    total = sum(heights) + 5 * (len(lines) - 1)
    y = y1 + (y2 - y1 - total) / 2
    for line, height in zip(lines, heights):
        width, _ = bbox(line, active_font)
        draw.text((x1 + (x2 - x1 - width) / 2, y), line, font=active_font, fill=navy)
        y += height + 5


# Backgrounds and grid.
draw.rectangle([x0, y0, xs[-1], ys[-1]], fill="white", outline=grid, width=3)
for column in range(5):
    draw.rectangle([xs[column], ys[0], xs[column + 1], ys[1]], fill=light_blue)
for row in range(6):
    draw.rectangle([xs[4], ys[row + 1], xs[5], ys[row + 2]], fill=hat_fill)
for x in xs:
    draw.line([(x, y0), (x, ys[-1])], fill=grid, width=2)
for y in ys:
    draw.line([(x0, y), (xs[-1], y)], fill=grid, width=2)
draw.line([(xs[4], y0), (xs[4], ys[-1])], fill=accent, width=4)
draw.line([(xs[5], y0), (xs[5], ys[-1])], fill=accent, width=4)

for column, label in enumerate(headers):
    draw_centered(label, (xs[column] + 12, y0 + 8, xs[column + 1] - 12, ys[1] - 8), font(31, bold=True))

for row, aspect in enumerate(aspects):
    top, bottom = ys[row + 1], ys[row + 2]
    draw_centered(aspect, (xs[0] + 22, top + 10, xs[1] - 22, bottom - 10), font(27, bold=True))
    for column in range(1, 5):
        draw_cell(data[row][column - 1], (xs[column] + 18, top + 13, xs[column + 1] - 18, bottom - 13), bold=(column == 4))

img.save(OUT, quality=95)
print(f"Generated and overflow-checked: {OUT}")
