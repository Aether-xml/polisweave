import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from cities import ARCHETYPES, CITY_TO_ID
from eval_urban import compute_urban_metrics, generate_with_grammar
from model import PolisConfig, PolisWeaveModel
from tokenizer import PolisTokenizer


def find_or_download_best(hf_ckpt_repo: str, run_name: str, hf_token: str) -> str:
    # 1. Kaggle Input (Add Input -> polisweave-faz3-train) veya yerel /kaggle/working içinde ara
    patterns = [
        f"/kaggle/input/**/{run_name}_best_ema.pt",
        f"/kaggle/working/**/{run_name}_best_ema.pt",
    ]
    for pat in patterns:
        hits = glob.glob(pat, recursive=True)
        if hits:
            print(f"[CKPT] Yerel Kaggle çıktısından bulundu: {hits[0]}")
            return hits[0]
    # 2. Hugging Face'ten indir
    dl = hf_hub_download(repo_id=hf_ckpt_repo, repo_type="model", filename=f"{run_name}/best_ema.pt", token=hf_token)
    print(f"[CKPT] HF Hub'dan indirildi: {dl}")
    return dl


def cleanup_and_push_hf(api: HfApi, hf_ckpt_repo: str, ckpt_path: str, run_name: str):
    print(f"[HF] {hf_ckpt_repo} gereksiz sanity kalintilari temizleniyor ve tarihce sıkıştırılıyor...")
    try:
        files = api.list_repo_files(repo_id=hf_ckpt_repo, repo_type="model")
        for f in files:
            if f.startswith("sanity-"):
                api.delete_file(path_in_repo=f, repo_id=hf_ckpt_repo, repo_type="model")
        api.super_squash_history(repo_id=hf_ckpt_repo, repo_type="model", branch="main", commit_message="Squash LFS history")
    except Exception as e:
        print(f"[HF INFO] Temizlik notu: {e}")

    print(f"[HF] {run_name}/best_ema.pt (Step 20k) HF'ye yükleniyor...")
    api.upload_file(path_or_fileobj=ckpt_path, path_in_repo=f"{run_name}/best_ema.pt", repo_id=hf_ckpt_repo, repo_type="model")
    print("[HF] Şampiyon model güvenle HF Hub'a yedeklendi!")


def split_cond_and_gen_for_svg(tok: PolisTokenizer, full_seq: list, cond_len: int, task_type: int):
    """Görev tipine göre görselleştirilecek saf harita tokenlarını ayırır."""
    gen_part = full_seq[cond_len:]
    if task_type in (0, 1):  # Unconditional veya In-Context (referans karoları üst üste çizme!)
        return gen_part
    # Infill (2) veya Roads->Bldgs (3): [COND_START .. COND_END] içindeki ipucunu + üretilen parçayı birleştir
    try:
        cs = full_seq.index(tok.COND_START) + 1
        ce = full_seq.index(tok.COND_END)
        return full_seq[cs:ce] + gen_part
    except ValueError:
        return gen_part


def main():
    hf_token = os.environ["HF_TOKEN"]
    api = HfApi(token=hf_token)
    hf_user = api.whoami()["name"]
    hf_data_repo = f"{hf_user}/polisweave-data"
    hf_ckpt_repo = f"{hf_user}/polisweave-checkpoints"
    run_name = "polisweave-base-22m"

    print("[INPUT] /kaggle/input icerigi:", os.listdir("/kaggle/input") if os.path.exists("/kaggle/input") else [])
    ckpt_path = find_or_download_best(hf_ckpt_repo, run_name, hf_token)
    try:
        cleanup_and_push_hf(api, hf_ckpt_repo, ckpt_path, run_name)
    except Exception as e:
        print(f"[HF WARN] Yedekleme atlandi (benchmark devam ediyor): {e}")

    data_dir = "/tmp/polisweave_memmap"
    os.makedirs(data_dir, exist_ok=True)
    if not os.path.exists(f"{data_dir}/test_tokens.bin"):
        snapshot_download(
            repo_id=hf_data_repo, repo_type="dataset",
            local_dir=data_dir, token=hf_token,
            allow_patterns=["test_*", "zeroshot_*", "meta.json"],
        )

    with open(f"{data_dir}/meta.json") as f:
        meta = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = PolisTokenizer(num_cities=len(CITY_TO_ID), num_archs=len(ARCHETYPES))
    cfg = PolisConfig(vocab_size=meta["vocab_size"], max_seq_len=1280, d_model=384, n_layers=16, n_loops=1)
    model = PolisWeaveModel(cfg).to(device)
    sd = {k: v.float() for k, v in torch.load(ckpt_path, map_location="cpu", weights_only=False).items()}
    model.load_state_dict(sd)
    model.eval()

    rng = random.Random(2026)
    task_names = {0: "Unconditional", 1: "ZeroShot In-Context", 2: "Urban Infilling", 3: "Roads->Buildings"}
    html_cards = []
    report = {}

    for split in ("test", "zeroshot"):
        tokens = np.memmap(f"{data_dir}/{split}_tokens.bin", dtype=np.uint16, mode="r")
        offsets = np.load(f"{data_dir}/{split}_offsets.npy")
        cond_lens = np.load(f"{data_dir}/{split}_cond_lens.npy")
        tasks = np.load(f"{data_dir}/{split}_tasks.npy")

        for ttype in (0, 1, 2, 3):
            idxs = [i for i, t in enumerate(tasks) if int(t) == ttype]
            chosen = rng.sample(idxs, min(24, len(idxs)))
            gen_maps, gt_maps = [], []
            for k_i, si in enumerate(chosen):
                st, en = int(offsets[si]), int(offsets[si + 1])
                clen = int(cond_lens[si])
                full = tokens[st:en].tolist()
                prompt = full[:clen]
                if split == "zeroshot" and len(prompt) > 1 and prompt[1] >= tok.tok2id["<CITY_00>"] and prompt[1] < tok.x_offset:
                    prompt[1] = tok.CITY_UNK
                gen_full = generate_with_grammar(model, tok, prompt, device, max_new_tokens=940, temperature=0.75, top_p=0.90)

                gen_vis = split_cond_and_gen_for_svg(tok, gen_full, clen, ttype)
                gt_vis = split_cond_and_gen_for_svg(tok, full, clen, ttype)
                gen_maps.append(gen_vis)
                gt_maps.append(gt_vis)

                if k_i < 3:
                    svg_gt = tok.render_svg(gt_vis, size_px=260, title=f"GERCEK | {split} | {task_names[ttype]}")
                    svg_pr = tok.render_svg(gen_vis, size_px=260, title=f"PolisWeave | {task_names[ttype]}")
                    html_cards.append(f"<div class='pair'>{svg_gt}{svg_pr}</div>")

            m_gen = compute_urban_metrics(tok, gen_maps)
            m_gt = compute_urban_metrics(tok, gt_maps)
            key = f"{split}/{task_names[ttype]}"
            report[key] = {
                "gen_poly_pct": round(m_gen["eval/valid_poly_pct"], 1),
                "gen_align_err": round(m_gen["eval/road_align_err_deg"], 2),
                "gt_align_err": round(m_gt["eval/road_align_err_deg"], 2),
                "gen_bcr": round(m_gen["eval/mean_bcr"], 3),
                "gt_bcr": round(m_gt["eval/mean_bcr"], 3),
            }
            a_g, a_r = np.sort(m_gen["_areas"]), np.sort(m_gt["_areas"])
            w1_area = float(np.mean(np.abs(np.interp(np.linspace(0,1,200), np.linspace(0,1,max(1,len(a_g))), a_g if len(a_g) else [0]) - np.interp(np.linspace(0,1,200), np.linspace(0,1,max(1,len(a_r))), a_r if len(a_r) else [0]))))
            print(f"[BENCH] {key:26s} | poly={m_gen['eval/valid_poly_pct']:5.1f}% | ovlp={m_gen['eval/bldg_overlap_pct']:4.1f}% | r_hit={m_gen['eval/road_collision_pct']:4.1f}% | cmplx={m_gen['eval/complex_bldg_pct']:4.1f}% vs {m_gt['eval/complex_bldg_pct']:4.1f}% | align={m_gen['eval/road_align_err_deg']:.1f} vs {m_gt['eval/road_align_err_deg']:.1f}deg | BCR={m_gen['eval/mean_bcr']:.3f} vs {m_gt['eval/mean_bcr']:.3f} | areaW1={w1_area:.1f}")

    os.makedirs("/kaggle/working", exist_ok=True)
    html_out = f"""<!doctype html><html><head><meta charset="utf-8"><title>PolisWeave Showcase</title>
    <style>body{{background:#020617;color:#e2e8f0;font-family:sans-serif;padding:16px}}.grid{{display:flex;flex-wrap:wrap;gap:16px}}.pair{{display:flex;gap:8px;background:#1e293b;padding:8px;border-radius:10px}}</style>
    </head><body><h1>PolisWeave-22M (Step 20k) — Gercek vs Uretilen Sehirler</h1><div class="grid">{''.join(html_cards)}</div></body></html>"""
    with open("/kaggle/working/polisweave_showcase.html", "w") as f:
        f.write(html_out)
    with open("/kaggle/working/benchmark_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\n[TAMAM] Showcase kaydedildi -> /kaggle/working/polisweave_showcase.html")


if __name__ == "__main__":
    main()
