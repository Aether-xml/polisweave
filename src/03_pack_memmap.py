import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from cities import CITIES
from tokenizer import PolisTokenizer


def build_task_sample(rec, city_ref_pool, tok: PolisTokenizer, rng: random.Random, is_train: bool):
    d4 = rng.randint(0, 7) if is_train else 0
    roads = tok.apply_d4_to_objects(rec["road_seqs"], is_bldg=False, d4_idx=d4)
    bldgs = tok.apply_d4_to_objects(rec["bldg_seqs"], is_bldg=True, d4_idx=d4)

    city_tok = tok.tok2id[f"<CITY_{rec['city_id']:02d}>"] if rng.random() < 0.5 else tok.CITY_UNK
    arch_tok = tok.tok2id[f"<ARCH_{rec['arch_id']}>"] if rng.random() < 0.7 else tok.ARCH_UNK

    p = rng.random()
    if p < 0.30 or len(city_ref_pool) < 3:
        cond = [tok.BOS, city_tok, arch_tok, tok.COND_START, tok.COND_END, tok.GEN_START]
        gen = [t for s in roads for t in s] + [t for s in bldgs for t in s] + [tok.EOS]
        return cond + gen, len(cond), 0
    elif p < 0.55:
        refs = rng.sample(city_ref_pool, 2)
        cond = [tok.BOS, tok.CITY_UNK, tok.ARCH_UNK, tok.COND_START]
        for ref in refs:
            rd4 = rng.randint(0, 7) if is_train else 0
            r_roads = tok.apply_d4_to_objects(ref["road_seqs"], False, rd4)
            r_bldgs = tok.apply_d4_to_objects(ref["bldg_seqs"], True, rd4)
            ref_toks = ([t for s in r_roads for t in s] + [t for s in r_bldgs for t in s])[:220]
            cond.append(tok.REF_PATCH)
            cond.extend(ref_toks)
        cond.extend([tok.TARGET_PATCH, tok.COND_END, tok.GEN_START])
        gen = [t for s in roads for t in s] + [t for s in bldgs for t in s] + [tok.EOS]
        return cond + gen, len(cond), 1
    elif p < 0.80:
        r_idx, b_idx = list(range(len(roads))), list(range(len(bldgs)))
        keep_r = set(rng.sample(r_idx, max(1, int(len(roads) * rng.uniform(0.35, 0.65)))))
        keep_b = set(rng.sample(b_idx, int(len(bldgs) * rng.uniform(0.15, 0.40))))
        cond = [tok.BOS, city_tok, arch_tok, tok.COND_START]
        gen = []
        for idx, s in enumerate(roads):
            (cond if idx in keep_r else gen).extend(s)
        for idx, s in enumerate(bldgs):
            (cond if idx in keep_b else gen).extend(s)
        cond.extend([tok.COND_END, tok.GEN_START])
        gen.append(tok.EOS)
        return cond + gen, len(cond), 2
    else:
        cond = [tok.BOS, city_tok, arch_tok, tok.COND_START]
        for s in roads:
            cond.extend(s)
        cond.extend([tok.COND_END, tok.GEN_START])
        gen = [t for s in bldgs for t in s] + [tok.EOS]
        return cond + gen, len(cond), 3


def pack_split(records, tok: PolisTokenizer, out_dir: str, split_name: str, epochs_aug: int, max_len: int, seed: int):
    rng = random.Random(seed)
    by_city = defaultdict(list)
    for r in records:
        by_city[r["city_id"]].append(r)

    bin_path = f"{out_dir}/{split_name}_tokens.bin"
    buf = []
    offsets = [0]
    total_toks = 0
    cond_lens = []
    task_types = []
    skipped = 0

    with open(bin_path, "wb") as f:
        for _ in range(epochs_aug):
            indices = list(range(len(records)))
            rng.shuffle(indices)
            for idx in indices:
                rec = records[idx]
                seq, clen, ttype = build_task_sample(rec, by_city[rec["city_id"]], tok, rng, is_train=(split_name == "train"))
                if len(seq) > max_len:
                    skipped += 1
                    continue
                buf.extend(seq)
                total_toks += len(seq)
                offsets.append(total_toks)
                cond_lens.append(clen)
                task_types.append(ttype)
                if len(buf) >= 1_000_000:
                    f.write(np.array(buf, dtype=np.uint16).tobytes())
                    buf.clear()
        if buf:
            f.write(np.array(buf, dtype=np.uint16).tobytes())
            buf.clear()

    np.save(f"{out_dir}/{split_name}_offsets.npy", np.array(offsets, dtype=np.int64))
    np.save(f"{out_dir}/{split_name}_cond_lens.npy", np.array(cond_lens, dtype=np.uint16))
    np.save(f"{out_dir}/{split_name}_tasks.npy", np.array(task_types, dtype=np.uint8))
    print(f"[PACK:{split_name}] {len(cond_lens):,} örnek | {total_toks:,} token | atlanan(>{max_len}): {skipped}")
    return len(cond_lens), total_toks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patches_pq", type=str, default="/kaggle/working/polisweave_patches/all_patches.parquet")
    parser.add_argument("--out_dir", type=str, default="/kaggle/working/polisweave_memmap")
    parser.add_argument("--train_aug", type=int, default=8)
    parser.add_argument("--max_len", type=int, default=1280)
    parser.add_argument("--hf_repo", type=str, default="", help="Boş bırakılırsa HF_TOKEN üzerinden otomatik <hf_user>/polisweave-data olur")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tok = PolisTokenizer(num_cities=len(CITIES), num_archs=6)
    table = pq.read_table(args.patches_pq).to_pylist()

    splits = defaultdict(list)
    for r in table:
        splits[r["split"]].append(r)

    meta = {"vocab_size": tok.vocab_size, "max_len": args.max_len, "splits": {}}
    for sp, aug in [("train", args.train_aug), ("val", 2), ("test", 2), ("zeroshot", 2)]:
        if splits[sp]:
            n_samp, n_tok = pack_split(splits[sp], tok, args.out_dir, sp, aug, args.max_len, seed=42)
            meta["splits"][sp] = {"samples": n_samp, "tokens": n_tok}

    with open(f"{args.out_dir}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    token = os.environ.get("HF_TOKEN")
    if token:
        api = HfApi(token=token)
        hf_user = api.whoami()["name"]
        repo_id = args.hf_repo or f"{hf_user}/polisweave-data"
        print(f"[HF] {repo_id} dataset reposu hazırlanıyor...")
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=args.out_dir, repo_id=repo_id, repo_type="dataset")
        api.upload_file(
            path_or_fileobj=args.patches_pq,
            path_in_repo="raw_patches/all_patches.parquet",
            repo_id=repo_id,
            repo_type="dataset",
        )
        print(f"[HF] Tamamlandı -> https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
