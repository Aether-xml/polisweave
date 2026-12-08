import math
from typing import Dict, List
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
import torch
import torch.nn.functional as F

from tokenizer import GRID_SIZE, PolisTokenizer


@torch.no_grad()
def generate_with_grammar(
    model,
    tok: PolisTokenizer,
    prompt_ids: List[int],
    device: torch.device,
    max_new_tokens: int = 920,
    temperature: float = 0.78,
    top_p: float = 0.90,
) -> List[int]:
    model.eval()
    seq = list(prompt_ids)
    cond_len = len(seq)
    state, cur_is_road, cur_pts = "OBJ_START", True, 0

    x0 = torch.tensor([seq], dtype=torch.long, device=device)
    p0 = torch.arange(cond_len, dtype=torch.long, device=device).unsqueeze(0)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        h, past_kvs = model.encode_hidden(x0, p0, attn_mask=None, past_kvs=None, use_cache=True)

    cur_pos = cond_len
    for _ in range(max_new_tokens):
        if cur_pos >= model.cfg.max_seq_len - 2:
            break
        logits = model.softcap_logits(h[:, -1, :])[0].float()

        allowed = torch.full_like(logits, float("-inf"))
        if state == "NEED_Y":
            allowed[tok.y_offset : tok.y_offset + GRID_SIZE] = 0.0
        elif state == "AFTER_Y":
            allowed[tok.x_offset : tok.x_offset + GRID_SIZE] = 0.0
            if cur_is_road and cur_pts >= 2:
                allowed[tok.END_R] = 0.0
            elif (not cur_is_road) and cur_pts >= 3:
                allowed[tok.END_B] = 0.0
        else:
            for tid in tok.road_start_ids | tok.bldg_start_ids:
                allowed[tid] = 0.0
            if len(seq) > cond_len + 10:
                allowed[tok.EOS] = 0.0

        probs = F.softmax((logits + allowed) / max(1e-4, temperature), dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        sorted_probs[cum - sorted_probs > top_p] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum()
        nxt = int(sorted_idx[torch.multinomial(sorted_probs, 1).item()].item())

        seq.append(nxt)
        if nxt == tok.EOS:
            break

        if state == "OBJ_START":
            cur_is_road = nxt in tok.road_start_ids
            cur_pts = 0
            state = "AFTER_Y"
        elif state == "NEED_Y":
            cur_pts += 1
            state = "AFTER_Y"
        elif state == "AFTER_Y":
            if nxt in (tok.END_R, tok.END_B):
                state = "OBJ_START"
            else:
                state = "NEED_Y"

        xn = torch.tensor([[nxt]], dtype=torch.long, device=device)
        pn = torch.tensor([[cur_pos]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            h, past_kvs = model.encode_hidden(xn, pn, attn_mask=None, past_kvs=past_kvs, use_cache=True)
        cur_pos += 1

    return seq


def compute_urban_metrics(tok: PolisTokenizer, token_seqs: List[List[int]]) -> Dict[str, float]:
    valid_polys, total_polys, complex_polys = 0, 0, 0
    overlap_bldgs, road_hit_bldgs = 0, 0
    align_errs: List[float] = []
    bcrs: List[float] = []
    areas: List[float] = []
    road_counts, bldg_counts = [], []

    for seq in token_seqs:
        roads, bldgs = tok.decode_to_objects(seq)
        road_counts.append(len(roads))
        bldg_counts.append(len(bldgs))

        r_lines, r_angles = [], []
        for _, pts in roads:
            if len(pts) >= 2:
                r_lines.append(LineString(pts))
                dx, dy = pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]
                r_angles.append(math.degrees(math.atan2(dy, dx)) % 90.0)

        valid_tile_polys = []
        area_sum = 0.0
        for _, pts in bldgs:
            total_polys += 1
            if len(pts) < 3:
                continue
            poly = Polygon(pts)
            if poly.is_valid and poly.area > 0:
                valid_polys += 1
                if len(pts) >= 5:
                    complex_polys += 1
                area_sum += poly.area
                areas.append(float(poly.area))
                valid_tile_polys.append(poly)
                if r_lines:
                    c = poly.centroid
                    nearest_i = min(range(len(r_lines)), key=lambda k: r_lines[k].distance(c))
                    best_len, best_ang = 0.0, 0.0
                    for i in range(len(pts)):
                        p1, p2 = pts[i], pts[(i + 1) % len(pts)]
                        L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                        if L > best_len:
                            best_len = L
                            best_ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 90.0
                    diff = abs(best_ang - r_angles[nearest_i])
                    align_errs.append(min(diff, 90.0 - diff))

        # Bina-Bina Örtüşme & Bina-Yol Çakışma Kontrolü
        if len(valid_tile_polys) >= 2:
            tree = shapely.STRtree(valid_tile_polys)
            idx_a, idx_b = tree.query(valid_tile_polys, predicate="intersects")
            overlapping = set()
            for a, b in zip(idx_a, idx_b):
                if a < b:
                    inter = valid_tile_polys[a].intersection(valid_tile_polys[b]).area
                    if inter > 0.08 * min(valid_tile_polys[a].area, valid_tile_polys[b].area):
                        overlapping.add(int(a))
                        overlapping.add(int(b))
            overlap_bldgs += len(overlapping)

        if r_lines and valid_tile_polys:
            rtree = shapely.STRtree(r_lines)
            b_hit, r_hit = rtree.query(valid_tile_polys, predicate="intersects")
            road_hit_bldgs += len(set(int(x) for x in b_hit))

        bcrs.append(area_sum / ((GRID_SIZE - 1) ** 2))

    return {
        "eval/valid_poly_pct": 100.0 * valid_polys / max(1, total_polys),
        "eval/complex_bldg_pct": 100.0 * complex_polys / max(1, valid_polys),
        "eval/bldg_overlap_pct": 100.0 * overlap_bldgs / max(1, valid_polys),
        "eval/road_collision_pct": 100.0 * road_hit_bldgs / max(1, valid_polys),
        "eval/road_align_err_deg": float(np.median(align_errs)) if align_errs else 45.0,
        "eval/mean_bcr": float(np.mean(bcrs)) if bcrs else 0.0,
        "eval/mean_roads": float(np.mean(road_counts)) if road_counts else 0.0,
        "eval/mean_bldgs": float(np.mean(bldg_counts)) if bldg_counts else 0.0,
        "_areas": areas,
    }
