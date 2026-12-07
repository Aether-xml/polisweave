import argparse
import inspect
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from overturemaps import core

from cities import CITIES


def resolve_release(explicit_release: str = "") -> str:
    if explicit_release:
        return explicit_release
    try:
        with urllib.request.urlopen("https://stac.overturemaps.org/catalog.json", timeout=10) as r:
            latest = json.loads(r.read().decode("utf-8")).get("latest")
            if latest:
                print(f"[STAC] En güncel Overture sürümü: {latest}")
                return latest
    except Exception as e:
        print(f"[STAC] Varsayılan sürüm kullanılacak ({e})")
    return ""


def fetch_table(overture_type: str, bbox, release: str) -> pa.Table:
    sig = inspect.signature(core.record_batch_reader).parameters
    kwargs = {"bbox": bbox}
    if "release" in sig and release:
        kwargs["release"] = release
    if "connect_timeout" in sig:
        kwargs["connect_timeout"] = 15
    if "request_timeout" in sig:
        kwargs["request_timeout"] = 60

    if "stac" in sig:
        try:
            reader = core.record_batch_reader(overture_type, stac=True, **kwargs)
            return reader.read_all()
        except Exception as e:
            print(f"    [WARN] STAC modu ({e}), standart S3 taramasına geçiliyor...")
            reader = core.record_batch_reader(overture_type, stac=False, **kwargs)
            return reader.read_all()

    reader = core.record_batch_reader(overture_type, **kwargs)
    return reader.read_all()


def save_city_buildings(tab: pa.Table, out_path: str) -> int:
    if tab.num_rows > 0 and "is_underground" in tab.column_names:
        mask = pc.invert(pc.fill_null(tab["is_underground"], False))
        tab = tab.filter(mask)

    cols = {}
    for col, typ in [("subtype", pa.string()), ("class", pa.string()), ("height", pa.float64()), ("num_floors", pa.float64())]:
        if col in tab.column_names and tab.num_rows > 0:
            cols[col] = pc.cast(tab[col], typ, safe=False)
        else:
            cols[col] = pa.nulls(tab.num_rows, type=typ)
    cols["geom_wkb"] = pc.cast(tab["geometry"], pa.binary()) if tab.num_rows > 0 else pa.array([], type=pa.binary())

    out_tab = pa.table(cols)
    pq.write_table(out_tab, out_path, compression="zstd")
    return out_tab.num_rows


def save_city_roads(tab: pa.Table, out_path: str) -> int:
    if tab.num_rows > 0 and "subtype" in tab.column_names:
        tab = tab.filter(pc.equal(tab["subtype"], "road"))

    cols = {
        "class": pc.cast(tab["class"], pa.string()) if (tab.num_rows > 0 and "class" in tab.column_names) else pa.array([], type=pa.string()),
        "geom_wkb": pc.cast(tab["geometry"], pa.binary()) if tab.num_rows > 0 else pa.array([], type=pa.binary()),
    }
    out_tab = pa.table(cols)
    pq.write_table(out_tab, out_path, compression="zstd")
    return out_tab.num_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="/tmp/overture_raw")
    parser.add_argument("--release", type=str, default="")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    release = resolve_release(args.release)
    total = len(CITIES)

    for idx, c in enumerate(CITIES, 1):
        b_out = f"{args.out_dir}/{c.name}_buildings.parquet"
        r_out = f"{args.out_dir}/{c.name}_roads.parquet"
        if os.path.exists(b_out) and os.path.exists(r_out):
            print(f"[{idx:2d}/{total}] {c.name:20s} [SKIP]")
            continue

        t0 = time.time()
        bbox = c.bbox_lonlat()
        b_tab = fetch_table("building", bbox, release)
        nb = save_city_buildings(b_tab, b_out)
        del b_tab

        r_tab = fetch_table("segment", bbox, release)
        nr = save_city_roads(r_tab, r_out)
        del r_tab

        dt = time.time() - t0
        print(f"[{idx:2d}/{total}] {c.name:20s}: {nb:7d} bina, {nr:6d} yol ({dt:.1f}s)")

    print("\n[TAMAM] Tüm 56 şehir hızla indirildi!")


if __name__ == "__main__":
    main()
