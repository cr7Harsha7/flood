"""
Build labeled contact sheets of the whole on-disk corpus so selection can be
driven by actual pixels (metadata is missing for ~88% of files). Each tile is
labeled with a running index + short image id; an index map is written so the
visual pick can be mapped back to files.
"""
import csv
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE   = Path(__file__).resolve().parent
IMAGES = HERE / "images"
OUTDIR = Path(r"C:\Users\arjun\AppData\Local\Temp\claude\E--Flood-data\c1d15382-24e5-4c3b-be38-e1b8bc2633a2\scratchpad")
OUTDIR.mkdir(parents=True, exist_ok=True)
IDXMAP = OUTDIR / "contact_index.csv"

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
COLS, ROWS = 8, 8            # 64 tiles per sheet
TILE_W, TILE_H = 232, 200    # image area
LABEL_H = 24
CELL_W, CELL_H = TILE_W, TILE_H + LABEL_H
PAD = 4

try:
    FONT = ImageFont.truetype("arial.ttf", 14)
except Exception:
    FONT = ImageFont.load_default()


def main():
    files = sorted(p for p in IMAGES.iterdir() if p.suffix.lower() in SUPPORTED)
    per_sheet = COLS * ROWS
    n_sheets = (len(files) + per_sheet - 1) // per_sheet
    print(f"{len(files)} images -> {n_sheets} sheets ({COLS}x{ROWS})")

    idx_rows = []
    for s in range(n_sheets):
        chunk = files[s * per_sheet:(s + 1) * per_sheet]
        sheet_w = COLS * (CELL_W + PAD) + PAD
        sheet_h = ROWS * (CELL_H + PAD) + PAD
        sheet = Image.new("RGB", (sheet_w, sheet_h), (250, 250, 250))
        draw = ImageDraw.Draw(sheet)

        for i, path in enumerate(chunk):
            gidx = s * per_sheet + i
            col, row = i % COLS, i // COLS
            x = PAD + col * (CELL_W + PAD)
            y = PAD + row * (CELL_H + PAD)
            try:
                im = Image.open(path).convert("RGB")
                im.thumbnail((TILE_W, TILE_H))
                ox = x + (TILE_W - im.width) // 2
                oy = y + (TILE_H - im.height) // 2
                sheet.paste(im, (ox, oy))
            except Exception as e:
                draw.rectangle([x, y, x + TILE_W, y + TILE_H], fill=(220, 220, 220))
                draw.text((x + 4, y + 4), f"ERR {e}"[:30], fill=(150, 0, 0), font=FONT)
            label = f"{gidx:03d} {path.stem[:8]}"
            ly = y + TILE_H
            draw.rectangle([x, ly, x + CELL_W, ly + LABEL_H], fill=(20, 20, 20))
            draw.text((x + 3, ly + 4), label, fill=(255, 255, 255), font=FONT)
            idx_rows.append({"idx": gidx, "sheet": s + 1,
                             "image_id": path.stem, "source_file": path.name})

        out = OUTDIR / f"contact_sheet_{s + 1}.png"
        sheet.save(out, "PNG")
        print(f"  wrote {out.name}  ({len(chunk)} tiles)")

    with open(IDXMAP, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "sheet", "image_id", "source_file"])
        w.writeheader()
        w.writerows(idx_rows)
    print(f"index map -> {IDXMAP}")


if __name__ == "__main__":
    main()
