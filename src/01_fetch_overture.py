import argparse
import json
import os
import sys
import urllib.request
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duckdb
from cities import CITIES

DEFAULT_RELEASE = "2026-11-18.0"


def resolve_release(explicit_release: str = "") -> str:
    if explicit_release:
        return explicit_release
    try:
        with urllib.request.urlopen("https://stac.overturemaps.org/catalog.json", timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
            latest = data.get("latest")
            if latest:
                print(f"[STAC] En güncel Overture sürümü: {latest}")
                return latest
    except Exception as e:
        print(f"[STAC] Otomatik çözümleme atlandı ({e}), varsayılan: {DEFAULT_RELEASE}")
    return DEFAULT_RELEASE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="/tmp/overture_raw")
    parser.add_argument("--release", type=str, default="")
    parser.add_argument("--regions", type=str, default="")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    release = resolve_release(args.release)
    bldg_s3 = f"s3://overturemaps-us-west-2/release/{release}/theme=buildings/type=building/*.parquet"
    road_s3 = f"s3://overturemaps-us-west-2/release/{release}/theme=transportation/type=segment/*.parquet"

    by_region = defaultdict(list)
    allowed_regions = set(args.regions.split(",")) if args.regions else None
    for c in CITIES:
        if allowed_regions and c.region not in allowed_regions:
            continue
        by_region[c.region].append(c)

    con = duckdb.connect()
    con.execute("INSTALL httpfs; INSTALL spatial; LOAD httpfs; LOAD spatial;")
    con.execute("SET s3_region='us-west-2';")
    con.execute("SET threads=4;")

    for region, cities in by_region.items():
        pending = [
            c for c in cities
            if not (
                os.path.exists(f"{args.out_dir}/{c.name}_buildings.parquet")
                and os.path.exists(f"{args.out_dir}/{c.name}_roads.parquet")
            )
        ]
        if not pending:
            print(f"[SKIP] {region} zaten hazır.")
            continue

        print(f"\n[FETCH] Bölge={region} | {len(pending)} şehir çekiliyor...")
        bbox_clauses = []
        for c in pending:
            xmin, ymin, xmax, ymax = c.bbox_lonlat()
            bbox_clauses.append(
                f"(bbox.xmax >= {xmin} AND bbox.xmin <= {xmax} AND bbox.ymax >= {ymin} AND bbox.ymin <= {ymax})"
            )
        where_or = " OR\n  ".join(bbox_clauses)

        bldg_tmp = f"{args.out_dir}/_tmp_{region}_bldgs.parquet"
        road_tmp = f"{args.out_dir}/_tmp_{region}_roads.parquet"

        print("  -> Binalar S3'ten indiriliyor...")
        con.execute(f"""
            COPY (
                SELECT
                    subtype, class, height, num_floors,
                    bbox.xmin AS xmin, bbox.ymin AS ymin,
                    bbox.xmax AS xmax, bbox.ymax AS ymax,
                    ST_AsWKB(geometry) AS geom_wkb
                FROM read_parquet('{bldg_s3}')
                WHERE (is_underground IS NULL OR is_underground = FALSE)
                  AND ({where_or})
            ) TO '{bldg_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)

        print("  -> Yollar S3'ten indiriliyor...")
        con.execute(f"""
            COPY (
                SELECT
                    subtype, class,
                    bbox.xmin AS xmin, bbox.ymin AS ymin,
                    bbox.xmax AS xmax, bbox.ymax AS ymax,
                    ST_AsWKB(geometry) AS geom_wkb
                FROM read_parquet('{road_s3}')
                WHERE subtype = 'road'
                  AND ({where_or})
            ) TO '{road_tmp}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """)

        for c in pending:
            xmin, ymin, xmax, ymax = c.bbox_lonlat()
            con.execute(f"""
                COPY (
                    SELECT subtype, class, height, num_floors, geom_wkb
                    FROM read_parquet('{bldg_tmp}')
                    WHERE xmax >= {xmin} AND xmin <= {xmax} AND ymax >= {ymin} AND ymin <= {ymax}
                ) TO '{args.out_dir}/{c.name}_buildings.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
            """)
            con.execute(f"""
                COPY (
                    SELECT class, geom_wkb
                    FROM read_parquet('{road_tmp}')
                    WHERE xmax >= {xmin} AND xmin <= {xmax} AND ymax >= {ymin} AND ymin <= {ymax}
                ) TO '{args.out_dir}/{c.name}_roads.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
            """)
            nb = con.execute(f"SELECT count(*) FROM read_parquet('{args.out_dir}/{c.name}_buildings.parquet')").fetchone()[0]
            nr = con.execute(f"SELECT count(*) FROM read_parquet('{args.out_dir}/{c.name}_roads.parquet')").fetchone()[0]
            print(f"     [OK] {c.name:20s}: {nb:7d} bina, {nr:6d} yol")

        os.remove(bldg_tmp)
        os.remove(road_tmp)

    print("\n[TAMAM] Tüm ham veriler hazır.")


if __name__ == "__main__":
    main()
