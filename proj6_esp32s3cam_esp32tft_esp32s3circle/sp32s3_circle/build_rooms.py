"""
Xu ly anh nha 3D isometric (assets/house_on.png) thanh 3 file nhi phan toi uu cho ESP32-S3 (data/):
  - house_on.bin  (240x240 RGB565 - tat ca 4 phong bat den vang am)
  - house_off.bin (240x240 RGB565 - tat ca 4 phong tat den, xanh dem lanh)
  - room_map.bin  (240x240 uint8  - ban do 4 phong theo DUNG TUONG 3D ISOMETRIC)

Chay: python build_rooms.py
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageEnhance
import struct

BASE = Path(__file__).parent
SRC = BASE / "assets" / "house_on.png"
DATA = BASE / "data"
DATA.mkdir(parents=True, exist_ok=True)

# 4 da giac bam sat dung tuong 3D isometric cua 4 phong tren anh 240x240:
# 1: Phong ngu (Tren-Trai)
# 2: Phong khach (Tren-Phai)
# 3: Phong lam viec + ban cong (Duoi-Trai)
# 4: Phong bep + an (Duoi-Phai)
ROOM_POLYGONS = {
    1: [(89, 34), (126, 56), (110, 66), (110, 92), (69, 116), (32, 92), (32, 68)],
    2: [(164, 34), (224, 70), (224, 102), (199, 118), (157, 96), (123, 117), (99, 102), (111, 92), (111, 66)],
    3: [(96, 101), (122, 117), (108, 126), (108, 152), (87, 165), (56, 158), (16, 134), (16, 118), (30, 108), (30, 92), (69, 116)],
    4: [(157, 97), (199, 122), (199, 146), (126, 193), (87, 165), (109, 152), (109, 126), (123, 117)],
}


def rgb_to_565(r: int, g: int, b: int) -> int:
    return ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)


def main():
    if not SRC.exists():
        raise FileNotFoundError(f"Khong tim thay anh goc: {SRC}")

    im = Image.open(SRC).convert("RGB")
    gray = im.convert("L")
    bbox = gray.point(lambda p: 255 if p > 14 else 0).getbbox()
    if bbox:
        bw = bbox[2] - bbox[0]
        bh = bbox[3] - bbox[1]
        side = int(max(bw, bh) * 1.12)
        cx = (bbox[0] + bbox[2]) // 2
        cy = (bbox[1] + bbox[3]) // 2
        left = max(0, cx - side // 2)
        top = max(0, cy - side // 2)
        im = im.crop((left, top, min(im.width, left + side), min(im.height, top + side)))

    im_on = im.resize((240, 240), Image.Resampling.LANCZOS)

    # Tao ban tat den (toi sau hon ~18%, nga xanh dem lanh ro ret giong anh mau)
    im_dim = ImageEnhance.Brightness(im_on).enhance(0.18)
    im_dim = ImageEnhance.Color(im_dim).enhance(0.42)

    # Ve mask da giac 4 phong chinh xac theo tuong 3D
    mask_img = Image.new("L", (240, 240), 0)
    dr = ImageDraw.Draw(mask_img)
    for room_id, poly in ROOM_POLYGONS.items():
        dr.polygon(poly, fill=room_id)

    px_on = im_on.load()
    px_dim = im_dim.load()
    px_mask = mask_img.load()

    buf_on = bytearray(240 * 240 * 2)
    buf_off = bytearray(240 * 240 * 2)
    room_map = bytearray(240 * 240)

    # Anh preview kiem chung (chi bat Phong 1 + Phong 4)
    verify_im = Image.new("RGB", (240, 240), (0, 0, 0))
    px_ver = verify_im.load()

    for y in range(240):
        for x in range(240):
            dx = x - 120
            dy = y - 120
            idx = y * 240 + x
            if dx * dx + dy * dy > 119 * 119:
                r_on = g_on = b_on = 0
                r_off = g_off = b_off = 0
                room = 0
            else:
                r_on, g_on, b_on = px_on[x, y]
                r_d, g_d, b_d = px_dim[x, y]
                r_off = int(r_d * 0.68)
                g_off = int(g_d * 0.86)
                b_off = min(255, int(b_d * 1.48))

                room = px_mask[x, y] if (r_on + g_on + b_on) >= 20 else 0

            struct.pack_into("<H", buf_on, idx * 2, rgb_to_565(r_on, g_on, b_on))
            struct.pack_into("<H", buf_off, idx * 2, rgb_to_565(r_off, g_off, b_off))
            room_map[idx] = room
            px_ver[x, y] = (r_on, g_on, b_on) if room in (1, 4) else (r_off, g_off, b_off)

    (DATA / "house_on.bin").write_bytes(buf_on)
    (DATA / "house_off.bin").write_bytes(buf_off)
    (DATA / "room_map.bin").write_bytes(room_map)
    verify_im.save(BASE / "assets" / "verify_rooms.png")
    print("[OK] Da tao lai room_map.bin bam sat tuong 3D + preview verify_rooms.png!")


if __name__ == "__main__":
    main()
