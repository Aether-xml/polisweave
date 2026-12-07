from typing import Dict, List, Tuple
import numpy as np

GRID_SIZE = 128
PATCH_METERS = 192.0

ROAD_CLASSES = ["R_ART", "R_STR", "R_ALY", "R_PTH"]
BLDG_CLASSES = ["B_UNK", "B_LOW", "B_MID", "B_HIGH", "B_CIV"]


class PolisTokenizer:
    def __init__(self, num_cities: int = 64, num_archs: int = 6):
        self.tokens: List[str] = []
        self._add = lambda t: self.tokens.append(t)

        for t in [
            "<PAD>", "<BOS>", "<EOS>", "<MASK>",
            "<COND_START>", "<COND_END>", "<GEN_START>",
            "<REF_PATCH>", "<TARGET_PATCH>",
            "<CITY_UNK>", "<ARCH_UNK>",
            "<END_R>", "<END_B>",
        ]:
            self._add(t)

        for t in ROAD_CLASSES:
            self._add(f"<{t}>")
        for t in BLDG_CLASSES:
            self._add(f"<{t}>")
        for i in range(num_archs):
            self._add(f"<ARCH_{i}>")
        for i in range(num_cities):
            self._add(f"<CITY_{i:02d}>")

        self.x_offset = len(self.tokens)
        for x in range(GRID_SIZE):
            self._add(f"<X_{x}>")
        self.y_offset = len(self.tokens)
        for y in range(GRID_SIZE):
            self._add(f"<Y_{y}>")

        self.tok2id: Dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self.vocab_size = len(self.tokens)

        self.PAD = self.tok2id["<PAD>"]
        self.BOS = self.tok2id["<BOS>"]
        self.EOS = self.tok2id["<EOS>"]
        self.MASK = self.tok2id["<MASK>"]
        self.COND_START = self.tok2id["<COND_START>"]
        self.COND_END = self.tok2id["<COND_END>"]
        self.GEN_START = self.tok2id["<GEN_START>"]
        self.REF_PATCH = self.tok2id["<REF_PATCH>"]
        self.TARGET_PATCH = self.tok2id["<TARGET_PATCH>"]
        self.CITY_UNK = self.tok2id["<CITY_UNK>"]
        self.ARCH_UNK = self.tok2id["<ARCH_UNK>"]
        self.END_R = self.tok2id["<END_R>"]
        self.END_B = self.tok2id["<END_B>"]

        self.road_start_ids = {self.tok2id[f"<{c}>"] for c in ROAD_CLASSES}
        self.bldg_start_ids = {self.tok2id[f"<{c}>"] for c in BLDG_CLASSES}

    def x_id(self, x: int) -> int:
        return self.x_offset + int(max(0, min(GRID_SIZE - 1, x)))

    def y_id(self, y: int) -> int:
        return self.y_offset + int(max(0, min(GRID_SIZE - 1, y)))

    def is_x(self, tid: int) -> bool:
        return self.x_offset <= tid < self.x_offset + GRID_SIZE

    def is_y(self, tid: int) -> bool:
        return self.y_offset <= tid < self.y_offset + GRID_SIZE

    def decode_xy(self, x_tid: int, y_tid: int) -> Tuple[int, int]:
        return x_tid - self.x_offset, y_tid - self.y_offset

    def encode_objects(
        self,
        roads: List[Tuple[str, np.ndarray]],
        bldgs: List[Tuple[str, np.ndarray]],
    ) -> Tuple[List[List[int]], List[List[int]]]:
        road_seqs: List[List[int]] = []
        for cls_name, pts in roads:
            seq = [self.tok2id[f"<{cls_name}>"]]
            for x, y in pts:
                seq.append(self.x_id(int(x)))
                seq.append(self.y_id(int(y)))
            seq.append(self.END_R)
            road_seqs.append(seq)

        bldg_seqs: List[List[int]] = []
        for cls_name, pts in bldgs:
            seq = [self.tok2id[f"<{cls_name}>"]]
            for x, y in pts:
                seq.append(self.x_id(int(x)))
                seq.append(self.y_id(int(y)))
            seq.append(self.END_B)
            bldg_seqs.append(seq)

        return road_seqs, bldg_seqs

    def apply_d4_to_objects(self, obj_seqs: List[List[int]], is_bldg: bool, d4_idx: int) -> List[List[int]]:
        if d4_idx == 0:
            return obj_seqs
        rot = d4_idx % 4
        flip = d4_idx >= 4
        max_c = GRID_SIZE - 1

        transformed = []
        for seq in obj_seqs:
            start_tok, end_tok = seq[0], seq[-1]
            coords = seq[1:-1]
            pts = []
            for i in range(0, len(coords), 2):
                x = coords[i] - self.x_offset
                y = coords[i + 1] - self.y_offset
                if flip:
                    x = max_c - x
                for _ in range(rot):
                    x, y = max_c - y, x
                pts.append((x, y))

            if is_bldg:
                if flip:
                    pts = pts[::-1]
                min_i = min(range(len(pts)), key=lambda k: (pts[k][1], pts[k][0]))
                pts = pts[min_i:] + pts[:min_i]

            out = [start_tok]
            for x, y in pts:
                out.append(self.x_id(x))
                out.append(self.y_id(y))
            out.append(end_tok)
            transformed.append((pts, out))

        if not is_bldg:
            transformed.sort(key=lambda item: (
                item[1][0],
                int(np.mean([p[1] for p in item[0]])) // 24,
                int(np.mean([p[0] for p in item[0]])),
            ))
        else:
            transformed.sort(key=lambda item: (
                int(np.mean([p[1] for p in item[0]])) // 20,
                int(np.mean([p[0] for p in item[0]])),
            ))
        return [item[1] for item in transformed]

    def decode_to_objects(self, token_ids: List[int]):
        roads, bldgs = [], []
        i, n = 0, len(token_ids)
        while i < n:
            t = token_ids[i]
            if t in self.road_start_ids or t in self.bldg_start_ids:
                is_road = t in self.road_start_ids
                cls_name = self.tokens[t][1:-1]
                end_tok = self.END_R if is_road else self.END_B
                i += 1
                pts = []
                while i + 1 < n and self.is_x(token_ids[i]) and self.is_y(token_ids[i + 1]):
                    pts.append(self.decode_xy(token_ids[i], token_ids[i + 1]))
                    i += 2
                if i < n and token_ids[i] == end_tok:
                    i += 1
                if (is_road and len(pts) >= 2) or (not is_road and len(pts) >= 3):
                    (roads if is_road else bldgs).append((cls_name, pts))
            else:
                i += 1
        return roads, bldgs

    def render_svg(self, token_ids: List[int], size_px: int = 384, title: str = "") -> str:
        roads, bldgs = self.decode_to_objects(token_ids)
        scale = size_px / (GRID_SIZE - 1)
        b_colors = {
            "B_UNK": "#cbd5e1", "B_LOW": "#e2e8f0",
            "B_MID": "#94a3b8", "B_HIGH": "#475569", "B_CIV": "#f59e0b",
        }
        r_style = {
            "R_ART": ("#ef4444", 3.2), "R_STR": ("#3b82f6", 2.0),
            "R_ALY": ("#64748b", 1.2), "R_PTH": ("#10b981", 1.0),
        }
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{size_px}" height="{size_px}" '
            f'viewBox="0 0 {size_px} {size_px}" style="background:#0f172a;border-radius:8px">',
        ]
        for cls_name, pts in bldgs:
            p_str = " ".join(f"{x*scale:.1f},{size_px - y*scale:.1f}" for x, y in pts)
            fill = b_colors.get(cls_name, "#cbd5e1")
            lines.append(
                f'<polygon points="{p_str}" fill="{fill}" fill-opacity="0.82" '
                f'stroke="#1e293b" stroke-width="0.6"/>'
            )
        for cls_name, pts in roads:
            p_str = " ".join(f"{x*scale:.1f},{size_px - y*scale:.1f}" for x, y in pts)
            col, w = r_style.get(cls_name, ("#3b82f6", 1.5))
            lines.append(
                f'<polyline points="{p_str}" fill="none" stroke="{col}" '
                f'stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>'
            )
        if title:
            lines.append(
                f'<text x="8" y="18" fill="#f8fafc" font-family="monospace" '
                f'font-size="12" font-weight="bold">{title}</text>'
            )
        lines.append("</svg>")
        return "\n".join(lines)
