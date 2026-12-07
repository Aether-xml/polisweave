import math
from typing import Dict, List, Tuple
import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
import torch
import torch.nn.functional as F

from dataset import build_prefix_packed_mask
from tokenizer import GRID_SIZE, PolisTokenizer


@torch.no_grad()
def generate_with_grammar(
    model,
    tok: PolisTokenizer,
    prompt_ids: List[int],
    device: torch.device,
    max_new_tokens: int = 750,
    temperature: float = 0.85,
    top_p: float = 0.92,
) -> List[int]:
    """
    Sonlu-Durum Gramer Maskeli Prefix-LM örnekleme:
    <X> sonrası daima <Y>, <Y> sonrası <X> veya <END_R>/<END_B> (en az 2 yol / 3 bina köşesi ile!).
    """
    model.eval()
    seq = list(prompt_ids)
    cond_len = len(seq)

    # Mevcut gramer durumunu takip et
    state = "OBJ_START"  # OBJ_START | NEED_Y | AFTER_Y
    cur_is_road = True
    cur_pts = 0

    for _ in range(max_new_tokens):
        x = torch.tensor([seq], dtype=torch.long, device=device)
        S = x.size(1)
        if S >= model.cfg.max_seq_len - 2:
            break
        pos = torch.arange(S, dtype=torch.long, device=device).unsqueeze(0)
        doc = torch.zeros((1, S), dtype=torch.int32, device=device)
        is_c = torch.zeros((1, S), dtype=torch.bool, device=device)
        is_c[0, :cond_len] = True
        mask = build_prefix_packed_mask(doc, is_c)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            h = model.encode_hidden(x, pos, mask)
        logits = model.softcap_logits(h[:, -1, :])[0].float()

        # Gramer kısıtı maskesi
        allowed = torch.full_like(logits, float("-inf"))
        if state == "NEED_Y":
            allowed[tok.y_offset : tok.y_offset + GRID_SIZE] = 0.0
        elif state == "AFTER_Y":
            allowed[tok.x_offset : tok.x_offset + GRID_SIZE] = 0.0
            if cur_is_road and cur_pts >= 2:
                allowed[tok.END_R] = 0.0
            elif (not cur_is_road) and cur_pts >= 3:
                allowed[tok.END_B] = 0.0
        else:  # OBJ_START
            for tid in tok.road_start_ids | tok.bldg_start_ids:
                allowed[tid] = 0.0
            if len(seq) > cond_len + 10:
                allowed[tok.EOS] = 0.0

        logits = logits + allowed
        probs = F.softmax(logits / max(1e-4, temperature), dim=-1)

        # Nucleus (Top-p) örnekleme
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        remove = cum - sorted_probs > top_p
        sorted_probs[remove] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum()
        nxt = int(sorted_idx[torch.multinomial(sorted_probs, 1).item()].item())

        seq.append(nxt)
        if nxt == tok.EOS:
            break

        if state == "OBJ_START":
            cur_is_road = nxt in tok.road_start_ids
            cur_pts = 0
            # Başlangıç sonrası mutlaka ilk X gelmeli -> AFTER_Y ilk X'e izin verir, END kapalıdır
            state = "AFTER_Y"
        elif state == "NEED_Y":
            cur_pts += 1
            state = "AFTER_Y"
        elif state == "AFTER_Y":
            if nxt in (tok.END_R, tok.END_B):
                state = "OBJ_START"
            else:
                state = "NEED_Y"

    return seq


def compute_urban_metrics(tok: PolisTokenizer, token_seqs: List[List[int]]) -> Dict[str, float]:
    valid_polys, total_polys = 0, 0
    align_errs: List[float] = []
    bcrs: List[float] = []
    road_counts, bldg_counts = [], []

    for seq in token_seqs:
        roads, bldgs = tok.decode_to_objects(seq)
        road_counts.append(len(roads))
        bldg_counts.append(len(bldgs))

        r_lines, r_angles = [], []
        for _, pts in roads:
            if len(pts) >= 2:
                r_lines.append(LineString(pts))
                dx = pts[-1][0] - pts[0][0]
                dy = pts[-1][1] - pts[0][1]
                r_angles.append(math.degrees(math.atan2(dy, dx)) % 90.0)

        area_sum = 0.0
        for _, pts in bldgs:
            total_polys += 1
            if len(pts) < 3:
                continue
            poly = Polygon(pts)
            if poly.is_valid and poly.area > 0:
                valid_polys += 1
                area_sum += poly.area
                if r_lines:
                    c = poly.centroid
                    nearest_i = min(range(len(r_lines)), key=lambda k: r_lines[k].distance(c))
                    # Binanın en uzun kenar açısını bul (mod 90°)
                    best_len, best_ang = 0.0, 0.0
                    for i in range(len(pts)):
                        p1, p2 = pts[i], pts[(i + 1) % len(pts)]
                        L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                        if L > best_len:
                            best_len = L
                            best_ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 90.0
                    diff = abs(best_ang - r_angles[nearest_i])
                    diff = min(diff, 90.0 - diff)
                    align_errs.append(diff)

        bcrs.append(area_sum / ((GRID_SIZE - 1) ** 2))

    return {
        "eval/valid_poly_pct": 100.0 * valid_polys / max(1, total_polys),
        "eval/road_align_err_deg": float(np.median(align_errs)) if align_errs else 45.0,
        "eval/mean_bcr": float(np.mean(bcrs)) if bcrs else 0.0,
        "eval/mean_roads": float(np.mean(road_counts)) if road_counts else 0.0,
        "eval/mean_bldgs": float(np.mean(bldg_counts)) if bldg_counts else 0.0,
    }
