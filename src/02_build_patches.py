import argparse
import gc
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Polygon, box
from shapely.ops import transform as shp_transform

from cities import ARCH_TO_ID, CITIES, CITY_TO_ID, CitySpec
from tokenizer import GRID_SIZE, PATCH_METERS, PolisTokenizer

ROAD_CLASS_MAP = {
    "motorway": "R_ART", "trunk": "R_ART", "primary": "R_ART", "secondary": "R_ART",
    "tertiary": "R_STR", "residential": "R_STR", "unclassified": "R_STR", "living_street": "R_STR",
    "service": "R_ALY", "alley": "R_ALY", "parking_aisle": "R_ALY", "driveway": "R_ALY",
    "pedestrian": "R_PTH", "footway": "R_PTH", "cycleway": "R_PTH", "path": "R_PTH", "steps": "R_PTH",
}
ROAD_PRIORITY = {"R_ART": 0, "R_STR": 1, "R_ALY": 2, "R_PTH": 3}


def extract_parts(geom, target_type: str):
    if geom.is_empty:
        return []
    if geom.geom_type == target_type:
        return [geom]
    out = []
    for g in getattr(geom, "geoms", []):
        out.extend(extract_parts(g, target_type))
    return out


def classify_building(subtype, bclass, height, num_floors, area_m2: float) -> str:
    st = str(subtype or "").lower()
    cl = str(bclass or "").lower()
    if st in {"commercial", "industrial", "civic", "education", "medical", "religious", "transportation"} or area_m2 > 2600.0:
        return "B_CIV"
    if num_floors is not None and not np.isnan(num_floors):
        if num_floors <= 2:
            return "B_LOW"
        elif num_floors <= 6:
            return "B_MID"
        return "B_HIGH"
    if height is not None and not np.isnan(height):
        if height <= 8.0:
            return "B_LOW"
        elif height <= 22.0:
            return "B_MID"
        return "B_HIGH"
    if st == "residential" and cl in {"house", "detached", "semidetached_house", "bungalow"} and area_m2 < 180.0:
        return "B_LOW"
    return "B_UNK"


def quantize_pt(x: float, y: float) -> Tuple[int, int]:
    qx = int(round(max(0.0, min(PATCH_METERS, x)) / PATCH_METERS * (GRID_SIZE - 1)))
    qy = int(round(max(0.0, min(PATCH_METERS, y)) / PATCH_METERS * (GRID_SIZE - 1)))
    return qx, qy


def dedup_consecutive(pts: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out = []
    for p in pts:
        if not out or out[-1] != p:
            out.append(p)
    return out


def remove_collinear_ring(pts: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if len(pts) <= 3:
        return pts
    out = []
    n = len(pts)
    for i in range(n):
        p0, p1, p2 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if cross != 0:
            out.append(p1)
    return out if len(out) >= 3 else pts


def merge_road_strokes(raw_lines: List[Tuple[str, LineString]]) -> List[Tuple[str, np.ndarray]]:
    edges_by_cls: Dict[str, List[List[Tuple[int, int]]]] = defaultdict(list)
    for rcls, line in raw_lines:
        simp = line.simplify(1.2, preserve_topology=False)
        coords = dedup_consecutive([quantize_pt(x, y) for x, y in simp.coords])
        if len(coords) >= 2:
            edges_by_cls[rcls].append(coords)

    final_strokes: List[Tuple[str, np.ndarray]] = []
    cos_thresh = math.cos(math.radians(35.0))

    for rcls, segs in edges_by_cls.items():
        adj = defaultdict(list)
        for eid, pts in enumerate(segs):
            adj[pts[0]].append((eid, 0))
            adj[pts[-1]].append((eid, 1))
        used = [False] * len(segs)

        def edge_dir(eid: int, at_end: int) -> Tuple[float, float]:
            pts = segs[eid]
            dx, dy = (pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) if at_end == 0 else (pts[-2][0] - pts[-1][0], pts[-2][1] - pts[-1][1])
            norm = math.hypot(dx, dy) + 1e-6
            return dx / norm, dy / norm

        for start_eid in range(len(segs)):
            if used[start_eid]:
                continue
            used[start_eid] = True
            chain = list(segs[start_eid])
            for side in (1, 0):
                while True:
                    tip = chain[-1] if side == 1 else chain[0]
                    cands = adj[tip]
                    if len(cands) != 2:
                        break
                    other = [c for c in cands if not used[c[0]]]
                    if len(other) != 1:
                        break
                    neid, nend = other[0]
                    p_prev = chain[-2] if side == 1 else chain[1]
                    vx, vy = tip[0] - p_prev[0], tip[1] - p_prev[1]
                    vn = math.hypot(vx, vy) + 1e-6
                    dx, dy = edge_dir(neid, nend)
                    if (vx / vn) * dx + (vy / vn) * dy < cos_thresh:
                        break
                    used[neid] = True
                    npts = segs[neid] if nend == 0 else segs[neid][::-1]
                    chain = (chain + npts[1:]) if side == 1 else (npts[::-1][:-1] + chain)
            chain = dedup_consecutive(chain)
            if len(chain) >= 2:
                final_strokes.append((rcls, np.array(chain, dtype=np.int16)))

    final_strokes.sort(key=lambda s: (
        ROAD_PRIORITY[s[0]],
        int(np.mean(s[1][:, 1])) // 24,
        int(np.mean(s[1][:, 0])),
    ))
    return final_strokes


def process_building_polygons(raw_polys: List[Tuple[str, Polygon]]) -> Tuple[List[Tuple[str, np.ndarray]], float]:
    bldgs: List[Tuple[str, np.ndarray]] = []
    total_area = 0.0
    for bcls, poly in raw_polys:
        area = poly.area
        if area < 16.0:
            continue
        total_area += area
        simp = poly.simplify(0.8, preserve_topology=True)
        for p in extract_parts(simp, "Polygon"):
            coords = list(p.exterior.coords)[:-1]
            qpts = dedup_consecutive([quantize_pt(x, y) for x, y in coords])
            if len(qpts) >= 2 and qpts[0] == qpts[-1]:
                qpts = qpts[:-1]
            qpts = remove_collinear_ring(qpts)
            if len(qpts) < 3:
                continue
            signed_a = sum(
                qpts[i][0] * qpts[(i + 1) % len(qpts)][1] - qpts[(i + 1) % len(qpts)][0] * qpts[i][1]
                for i in range(len(qpts))
            )
            if signed_a == 0:
                continue
            if signed_a < 0:
                qpts = qpts[::-1]
            min_i = min(range(len(qpts)), key=lambda k: (qpts[k][1], qpts[k][0]))
            qpts = qpts[min_i:] + qpts[:min_i]
            bldgs.append((bcls, np.array(qpts, dtype=np.int16)))

    bldgs.sort(key=lambda b: (
        int(np.mean(b[1][:, 1])) // 20,
        int(np.mean(b[1][:, 0])),
    ))
    return bldgs, total_area


def extract_city_patches(city: CitySpec, raw_dir: str, tok: PolisTokenizer, stride_m: float = 144.0):
    b_path = f"{raw_dir}/{city.name}_buildings.parquet"
    r_path = f"{raw_dir}/{city.name}_roads.parquet"
    if not (os.path.exists(b_path) and os.path.exists(r_path)):
        print(f"[WARN] Eksik dosya: {city.name}")
        return []

    btab = pq.read_table(b_path)
    rtab = pq.read_table(r_path)
    if btab.num_rows == 0 or rtab.num_rows == 0:
        return []

    xmin, ymin, xmax, ymax = city.bbox_lonlat()
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{city.utm_epsg}", always_xy=True)
    x0, y0 = tf.transform(xmin, ymin)
    x1, y1 = tf.transform(xmax, ymax)

    def to_local(xs, ys, zs=None):
        tx, ty = tf.transform(xs, ys)
        return (tx - x0, ty - y0)

    b_geoms = [shp_transform(to_local, g) for g in shapely.from_wkb([bytes(w) for w in btab["geom_wkb"].to_pylist()])]
    r_geoms = [shp_transform(to_local, g) for g in shapely.from_wkb([bytes(w) for w in rtab["geom_wkb"].to_pylist()])]
    b_geoms = [g if g.is_valid else shapely.make_valid(g) for g in b_geoms]

    b_subtypes = btab["subtype"].to_pylist()
    b_classes = btab["class"].to_pylist()
    b_heights = btab["height"].to_pylist()
    b_floors = btab["num_floors"].to_pylist()
    r_classes = rtab["class"].to_pylist()

    b_tree = shapely.STRtree(b_geoms)
    r_tree = shapely.STRtree(r_geoms)

    nx = max(1, int(((x1 - x0) - PATCH_METERS) // stride_m) + 1)
    ny = max(1, int(((y1 - y0) - PATCH_METERS) // stride_m) + 1)
    tile_boxes, tile_rc = [], []
    for gy in range(ny):
        for gx in range(nx):
            tx, ty = gx * stride_m, gy * stride_m
            tile_boxes.append(box(tx, ty, tx + PATCH_METERS, ty + PATCH_METERS))
            tile_rc.append((gx, gy, tx, ty))

    t_b_idx, b_idx = b_tree.query(tile_boxes, predicate="intersects")
    t_r_idx, r_idx = r_tree.query(tile_boxes, predicate="intersects")
    tile_bldgs, tile_roads = defaultdict(list), defaultdict(list)
    for ti, bi in zip(t_b_idx, b_idx):
        tile_bldgs[int(ti)].append(int(bi))
    for ti, ri in zip(t_r_idx, r_idx):
        tile_roads[int(ti)].append(int(ri))

    city_id = CITY_TO_ID[city.name]
    arch_id = ARCH_TO_ID[city.archetype]
    patch_area = PATCH_METERS * PATCH_METERS
    records = []

    for ti, (gx, gy, tx, ty) in enumerate(tile_rc):
        bis, ris = tile_bldgs.get(ti, []), tile_roads.get(ti, [])
        if len(bis) < 5 or len(ris) < 2:
            continue
        tbox = tile_boxes[ti]

        local_lines, total_road_len = [], 0.0
        for ri in ris:
            rc = ROAD_CLASS_MAP.get(str(r_classes[ri] or "").lower())
            if rc is None:
                continue
            clipped = r_geoms[ri].intersection(tbox)
            for p in extract_parts(clipped, "LineString"):
                if p.length >= 3.0:
                    total_road_len += p.length
                    local_lines.append((rc, shapely.affinity.translate(p, xoff=-tx, yoff=-ty)))
        if total_road_len < 120.0:
            continue

        local_polys = []
        for bi in bis:
            orig = b_geoms[bi]
            orig_area = max(1.0, orig.area)
            clipped = orig.intersection(tbox)
            for p in extract_parts(clipped, "Polygon"):
                if p.area >= 16.0 and (p.area / orig_area) >= 0.30:
                    bcls = classify_building(b_subtypes[bi], b_classes[bi], b_heights[bi], b_floors[bi], orig_area)
                    local_polys.append((bcls, shapely.affinity.translate(p, xoff=-tx, yoff=-ty)))

        roads = merge_road_strokes(local_lines)
        bldgs, b_area = process_building_polygons(local_polys)
        bcr = b_area / patch_area
        if len(roads) < 2 or len(bldgs) < 5 or not (0.03 <= bcr <= 0.78):
            continue

        road_seqs, bldg_seqs = tok.encode_objects(roads, bldgs)
        if sum(len(s) for s in road_seqs) + sum(len(s) for s in bldg_seqs) > 920:
            continue

        if city.holdout:
            split = "zeroshot"
        else:
            macro_id = ((gx // 2) * 3 + (gy // 2)) % 14
            split = "val" if macro_id == 0 else ("test" if macro_id == 1 else "train")

        records.append({
            "city_id": city_id, "arch_id": arch_id, "city_name": city.name,
            "split": split, "gx": gx, "gy": gy,
            "n_roads": len(road_seqs), "n_bldgs": len(bldg_seqs),
            "bcr": float(bcr), "road_seqs": road_seqs, "bldg_seqs": bldg_seqs,
        })

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, default="/tmp/overture_raw")
    parser.add_argument("--out_dir", type=str, default="/kaggle/working/polisweave_patches")
    args = parser.parse_args()

    os.makedirs(f"{args.out_dir}/svg_check", exist_ok=True)
    os.makedirs(f"{args.out_dir}/cities", exist_ok=True)
    tok = PolisTokenizer(num_cities=len(CITIES), num_archs=6)

    tables = []
    for city in CITIES:
        c_pq = f"{args.out_dir}/cities/{city.name}.parquet"
        if os.path.exists(c_pq):
            t = pq.read_table(c_pq)
            print(f"[SKIP] {city.name:20s}: önbellekten ({t.num_rows} karo)")
            if t.num_rows > 0:
                tables.append(t)
            continue

        recs = extract_city_patches(city, args.raw_dir, tok)
        print(f"[PATCH] {city.name:20s} ({'HOLDOUT' if city.holdout else 'TRAIN  '}): {len(recs):5d} temiz karo")
        if recs:
            sample = recs[len(recs) // 2]
            flat = [t for s in sample["road_seqs"] for t in s] + [t for s in sample["bldg_seqs"] for t in s]
            with open(f"{args.out_dir}/svg_check/{city.name}.svg", "w") as f:
                f.write(tok.render_svg(flat, title=f"{city.name} ({sample['n_roads']}R/{sample['n_bldgs']}B)"))
            t = pa.Table.from_pylist(recs)
            pq.write_table(t, c_pq, compression="zstd")
            tables.append(t)
        del recs
        gc.collect()

    full_table = pa.concat_tables(tables)
    out_pq = f"{args.out_dir}/all_patches.parquet"
    pq.write_table(full_table, out_pq, compression="zstd")
    print(f"\n[KAYIT] Toplam {full_table.num_rows:,} temiz kentsel karo -> {out_pq}")
    splits_col = full_table["split"].to_pylist()
    for sp in ("train", "val", "test", "zeroshot"):
        print(f"  {sp:10s}: {splits_col.count(sp):,}")


if __name__ == "__main__":
    main()
