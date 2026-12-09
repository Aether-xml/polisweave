import glob
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from cities import ARCHETYPES, CITIES, CITY_TO_ID
from eval_urban import compute_urban_metrics, generate_with_grammar
from export_onnx import export_model_to_onnx
from model import PolisConfig, PolisWeaveModel, apply_rope
from tokenizer import PolisTokenizer
from train_diffusion import generate_diffusion_remdm


def locate_ckpt(run_name: str, hf_ckpt_repo: str, hf_token: str) -> str:
    hits = glob.glob(f"/kaggle/input/**/{run_name}_best_ema.pt", recursive=True) + glob.glob(f"/kaggle/working/**/{run_name}_best_ema.pt", recursive=True)
    if hits:
        print(f"[CKPT] Yerelden bulundu: {hits[0]}")
        return hits[0]
    dl = hf_hub_download(repo_id=hf_ckpt_repo, repo_type="model", filename=f"{run_name}/best_ema.pt", token=hf_token)
    print(f"[CKPT] HF Hub'dan indirildi: {dl}")
    return dl


def load_model(ckpt_path: str, cfg: PolisConfig, device: torch.device) -> PolisWeaveModel:
    m = PolisWeaveModel(cfg).to(device)
    sd = {k: v.float() for k, v in torch.load(ckpt_path, map_location="cpu", weights_only=False).items()}
    m.load_state_dict(sd)
    m.eval()
    return m


def split_vis(tok: PolisTokenizer, full_seq: list, cond_len: int, ttype: int):
    gen_part = full_seq[cond_len:]
    if ttype in (0, 1):
        return gen_part
    try:
        cs = full_seq.index(tok.COND_START) + 1
        ce = full_seq.index(tok.COND_END)
        return full_seq[cs:ce] + gen_part
    except ValueError:
        return gen_part


def wasserstein_1d(a, b) -> float:
    ag, ar = np.sort(a) if len(a) else np.array([0.0]), np.sort(b) if len(b) else np.array([0.0])
    q = np.linspace(0.0, 1.0, 200)
    return float(np.mean(np.abs(np.interp(q, np.linspace(0, 1, len(ag)), ag) - np.interp(q, np.linspace(0, 1, len(ar)), ar))))


@torch.no_grad()
def extract_urban_dna_and_attention(base_model: PolisWeaveModel, tok: PolisTokenizer, patches_pq: str, device: torch.device, out_dir: str):
    print("\n[FAZ 5B] 56 Şehrin Kentsel DNA Haritası (t-SNE/PCA) & Attention Head Analizi çıkarılıyor...")
    rows = pq.read_table(patches_pq).to_pylist()
    by_city = {c.name: [] for c in CITIES}
    for r in rows:
        if len(by_city[r["city_name"]]) < 24:
            by_city[r["city_name"]].append(r)

    city_vecs, city_meta = [], []
    for c in CITIES:
        recs = by_city[c.name]
        if not recs:
            continue
        vecs = []
        for r in recs[:20]:
            # Şehir ID'si GİZLENEREK (CITY_UNK) sadece saf sokak+bina geometrisinden temsil çıkar!
            seq = [tok.BOS, tok.CITY_UNK, tok.ARCH_UNK, tok.COND_START, tok.COND_END, tok.GEN_START]
            seq += [t for s in r["road_seqs"] for t in s] + [t for s in r["bldg_seqs"] for t in s]
            seq = seq[:768]
            x = torch.tensor([seq], dtype=torch.long, device=device)
            pos = torch.arange(len(seq), dtype=torch.long, device=device).unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                h = base_model.encode_hidden(x, pos, attn_mask=None)
            vecs.append(h[0, 6:].float().mean(dim=0).cpu().numpy())

        mean_vec = np.mean(vecs, axis=0)
        city_vecs.append(mean_vec)
        sample_flat = [t for s in recs[0]["road_seqs"] for t in s] + [t for s in recs[0]["bldg_seqs"] for t in s]
        city_meta.append({
            "name": c.name, "archetype": c.archetype, "holdout": c.holdout,
            "svg": tok.render_svg(sample_flat, size_px=160, title=c.name),
        })

    X = np.stack(city_vecs, axis=0)
    X_pca = PCA(n_components=min(16, len(X) - 1), random_state=42).fit_transform(X)
    coords = TSNE(n_components=2, perplexity=min(12, len(X) - 1), random_state=42, init="pca", learning_rate="auto").fit_transform(X_pca)

    arch_colors = {
        "ARCH_ORGANIC": "#f59e0b", "ARCH_COURTYARD": "#3b82f6",
        "ARCH_GRID": "#ef4444", "ARCH_SUBURB": "#10b981",
        "ARCH_ASIAN": "#a855f7", "ARCH_MODERN": "#06b6d4",
    }
    dots_js = []
    for (x2d, y2d), m in zip(coords, city_meta):
        dots_js.append({**m, "x": float(x2d), "y": float(y2d), "color": arch_colors.get(m["archetype"], "#fff")})

    dna_html = f"""<!doctype html><html><head><meta charset="utf-8"><title>PolisWeave Urban DNA Atlas</title>
    <style>body{{background:#020617;color:#e2e8f0;font-family:sans-serif;margin:16px}}#wrap{{display:flex;gap:16px;flex-wrap:wrap}}svg#map{{background:#0f172a;border-radius:10px;max-width:100%}}#card{{background:#1e293b;padding:12px;border-radius:10px;min-width:220px}}</style></head>
    <body><h2>PolisWeave — 56 Küresel Şehrin Etiketsiz "Kentsel DNA" Haritası (t-SNE)</h2>
    <p>Modeller CITY_UNK ile sadece sokak & bina geometrisini gördü. ★ = Eğitimde hiç görülmemiş Zero-Shot şehirler.</p>
    <div id="wrap"><svg id="map" width="760" height="540" viewBox="-65 -65 130 130"></svg><div id="card">Bir şehre dokun</div></div>
    <script>
    const DATA = {json.dumps(dots_js)};
    const svg = document.getElementById("map"), card = document.getElementById("card");
    const xs = DATA.map(d=>d.x), ys = DATA.map(d=>d.y);
    const sx = v => ((v - Math.min(...xs)) / (Math.max(...xs)-Math.min(...xs)+1e-6) - 0.5) * 112;
    const sy = v => ((v - Math.min(...ys)) / (Math.max(...ys)-Math.min(...ys)+1e-6) - 0.5) * 112;
    DATA.forEach(d => {{
      const g = document.createElementNS("http://www.w3.org/2000/svg","g");
      const c = document.createElementNS("http://www.w3.org/2000/svg","circle");
      const px = sx(d.x), py = sy(d.y);
      c.setAttribute("cx", px); c.setAttribute("cy", py); c.setAttribute("r", d.holdout ? 2.6 : 1.9);
      c.setAttribute("fill", d.color); if(d.holdout){{c.setAttribute("stroke","#fff");c.setAttribute("stroke-width","0.7");}}
      const t = document.createElementNS("http://www.w3.org/2000/svg","text");
      t.setAttribute("x", px+2.3); t.setAttribute("y", py+1); t.setAttribute("fill","#cbd5e1"); t.setAttribute("font-size","2.6");
      t.textContent = (d.holdout ? "★ " : "") + d.name;
      g.appendChild(c); g.appendChild(t); g.style.cursor="pointer";
      g.onclick = () => card.innerHTML = `<h3>${{d.name}}</h3><p>${{d.archetype}} ${{d.holdout?"(ZERO-SHOT)":""}}</p>${{d.svg}}`;
      svg.appendChild(g);
    }});
    </script></body></html>"""
    with open(f"{out_dir}/polisweave_urban_dna.html", "w") as f:
        f.write(dna_html)

    # Attention Head Analizi (1 örnek Roads->Buildings üzerinde hangi head yola/önceki binaya odaklanıyor?)
    sample = next((r for r in rows if r["city_name"] == "istanbul_beyoglu" and r["n_bldgs"] >= 8), rows[0])
    r_toks = [t for s in sample["road_seqs"] for t in s]
    b_toks = [t for s in sample["bldg_seqs"] for t in s]
    seq = ([tok.BOS, tok.CITY_UNK, tok.ARCH_UNK, tok.COND_START] + r_toks + [tok.COND_END, tok.GEN_START] + b_toks)[:640]
    gen_start = seq.index(tok.GEN_START) + 1
    x = torch.tensor([seq], dtype=torch.long, device=device)
    pos = torch.arange(len(seq), dtype=torch.long, device=device).unsqueeze(0)

    x0 = base_model.x0_norm(base_model.tok_emb(x))
    ve = base_model.ve_emb(x)
    cur_x, skips = x0, []
    half = base_model.cfg.n_layers // 2
    head_stats = []
    for li, blk in enumerate(base_model.blocks):
        if li < half:
            skips.append(cur_x)
        else:
            cur_x = cur_x + base_model.unet_lambdas[li - half] * skips[base_model.cfg.n_layers - 1 - li]
        cur_x = cur_x + base_model.x0_lambdas[li] * x0
        h_in = blk.n1(cur_x)
        B, S, _ = h_in.shape
        att = blk.attn
        q = apply_rope(att.q_norm(att.wq(h_in).view(B, S, att.n_heads, att.head_dim).transpose(1, 2)), pos, base_model.cos_cache, base_model.sin_cache)
        k = apply_rope(att.k_norm(att.wk(h_in).view(B, S, att.n_kv_heads, att.head_dim).transpose(1, 2)), pos, base_model.cos_cache, base_model.sin_cache)
        k_rep = k.repeat_interleave(att.n_rep, dim=1)
        scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) / math.sqrt(att.head_dim)
        # Prefix mask uygula
        idx = torch.arange(S, device=device)
        allow = (idx.unsqueeze(0) <= idx.unsqueeze(1)) | ((idx < gen_start).unsqueeze(0) & (idx < gen_start).unsqueeze(1))
        scores = scores.masked_fill(~allow.unsqueeze(0).unsqueeze(0), -1e9)
        probs = F.softmax(scores, dim=-1)[0]  # (H, S, S)
        for hi in range(att.n_heads):
            road_attn = float(probs[hi, gen_start:, 4 : gen_start - 2].sum(dim=-1).mean().item())
            self_bldg_attn = float(torch.diagonal(probs[hi, gen_start:, gen_start:], offset=-2).mean().item()) if S > gen_start + 2 else 0.0
            head_stats.append((road_attn, self_bldg_attn, li, hi))
        use_ve = ve if (li < 2 or li >= base_model.cfg.n_layers - 2) else None
        cur_x = blk(cur_x, pos, base_model.cos_cache, base_model.sin_cache, None, ve=use_ve)

    head_stats.sort(key=lambda t: t[0], reverse=True)
    print("[INTERP] En güçlü 'Yol Teğeti Okuyan' Attention Head'ler (Bina -> Yol Dikkati):")
    for ra, sa, li, hi in head_stats[:5]:
        print(f"   Layer {li:2d} Head {hi}: Yol Dikkati = {ra*100:.1f}% | Önceki Köşe(t-2) = {sa*100:.1f}%")


def main():
    hf_token = os.environ["HF_TOKEN"]
    api = HfApi(token=hf_token)
    hf_user = api.whoami()["name"]
    hf_data_repo = f"{hf_user}/polisweave-data"
    hf_ckpt_repo = f"{hf_user}/polisweave-checkpoints"
    out_dir = "/kaggle/working/faz5_results"
    os.makedirs(out_dir, exist_ok=True)

    data_dir = "/tmp/polisweave_memmap"
    os.makedirs(data_dir, exist_ok=True)
    if not os.path.exists(f"{data_dir}/test_tokens.bin") or not os.path.exists(f"{data_dir}/raw_patches/all_patches.parquet"):
        snapshot_download(
            repo_id=hf_data_repo, repo_type="dataset", local_dir=data_dir, token=hf_token,
            allow_patterns=["test_*", "zeroshot_*", "meta.json", "raw_patches/all_patches.parquet"],
        )

    with open(f"{data_dir}/meta.json") as f:
        meta = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = PolisTokenizer(num_cities=len(CITY_TO_ID), num_archs=len(ARCHETYPES))

    # 3 Şampiyon Modeli Yükle
    p_base = locate_ckpt("polisweave-base-22m", hf_ckpt_repo, hf_token)
    p_loop = locate_ckpt("polisweave-looped-10m", hf_ckpt_repo, hf_token)
    p_mdlm = locate_ckpt("polisweave-mdlm-20m", hf_ckpt_repo, hf_token)

    # Looped ve MDLM'yi de HF'ye yedekle (Public/Temiz)
    for rname, cpath in [("polisweave-looped-10m", p_loop), ("polisweave-mdlm-20m", p_mdlm)]:
        try:
            api.upload_file(path_or_fileobj=cpath, path_in_repo=f"{rname}/best_ema.pt", repo_id=hf_ckpt_repo, repo_type="model")
        except Exception as e:
            print(f"[HF INFO] {rname} yükleme notu: {e}")

    m_base = load_model(p_base, PolisConfig(vocab_size=meta["vocab_size"], max_seq_len=1280, d_model=384, n_layers=16, n_loops=1), device)
    m_loop = load_model(p_loop, PolisConfig(vocab_size=meta["vocab_size"], max_seq_len=1280, d_model=384, n_layers=16, n_loops=3), device)
    m_mdlm = load_model(p_mdlm, PolisConfig(vocab_size=meta["vocab_size"], max_seq_len=1280, d_model=384, n_layers=16, n_loops=1, mtp_depth=1), device)

    # 1. ONNX İhracı (Base-22M ve Looped-10M)
    print("\n[FAZ 5A] ONNX INT8 İhracı başlatılıyor...")
    export_model_to_onnx(m_base, f"{out_dir}/polisweave_base_22m")
    export_model_to_onnx(m_loop, f"{out_dir}/polisweave_looped_10m")
    # CPU export sonrası modelleri tekrar GPU'ya al
    m_base, m_loop = m_base.to(device), m_loop.to(device)

    # 2. Urban DNA t-SNE & Attention Interpretability
    import math
    globals()["math"] = math
    extract_urban_dna_and_attention(m_base, tok, f"{data_dir}/raw_patches/all_patches.parquet", device, out_dir)

    # 3. 3-Model Kafa Kafaya Düello (Test + ZeroShot <CITY_UNK> Düzeltmeli & 940 Token)
    print("\n[FAZ 5C] 3-Model Bilimsel Kıyaslama (Base-22M vs Looped-10M vs MDLM-20M)...")
    rng = random.Random(2026)
    task_names = {0: "Unconditional", 1: "ZeroShot In-Context", 2: "Urban Infilling", 3: "Roads->Buildings"}
    html_rows, final_report = [], {}

    for split in ("test", "zeroshot"):
        tokens = np.memmap(f"{data_dir}/{split}_tokens.bin", dtype=np.uint16, mode="r")
        offsets = np.load(f"{data_dir}/{split}_offsets.npy")
        cond_lens = np.load(f"{data_dir}/{split}_cond_lens.npy")
        tasks = np.load(f"{data_dir}/{split}_tasks.npy")

        for ttype in (0, 1, 2, 3):
            idxs = [i for i, t in enumerate(tasks) if int(t) == ttype]
            chosen = rng.sample(idxs, min(20, len(idxs)))
            gt_maps, res_maps = [], {"Base-22M": [], "Looped-10M": [], "MDLM-20M": []}

            for k_i, si in enumerate(chosen):
                st, en = int(offsets[si]), int(offsets[si + 1])
                clen = int(cond_lens[si])
                full = tokens[st:en].tolist()
                prompt = full[:clen]
                if split == "zeroshot" and len(prompt) > 1 and tok.tok2id["<CITY_00>"] <= prompt[1] < tok.x_offset:
                    prompt[1] = tok.CITY_UNK

                gt_vis = split_vis(tok, full, clen, ttype)
                gt_maps.append(gt_vis)

                g_base = split_vis(tok, generate_with_grammar(m_base, tok, prompt, device, max_new_tokens=940, temperature=0.75, top_p=0.90), clen, ttype)
                g_loop = split_vis(tok, generate_with_grammar(m_loop, tok, prompt, device, max_new_tokens=940, temperature=0.75, top_p=0.90), clen, ttype)
                g_mdlm = split_vis(tok, generate_diffusion_remdm(m_mdlm, tok, prompt, device, gen_len=min(540, 1270 - clen), steps=48, temperature=0.78), clen, ttype)

                res_maps["Base-22M"].append(g_base)
                res_maps["Looped-10M"].append(g_loop)
                res_maps["MDLM-20M"].append(g_mdlm)

                if k_i < 2:
                    s_gt = tok.render_svg(gt_vis, size_px=220, title=f"GERCEK | {split} | {task_names[ttype]}")
                    s_ba = tok.render_svg(g_base, size_px=220, title="Base-22M (AR+MTP)")
                    s_lo = tok.render_svg(g_loop, size_px=220, title="Looped-10M (Recurrent)")
                    s_md = tok.render_svg(g_mdlm, size_px=220, title="MDLM-20M (Diffusion)")
                    html_rows.append(f"<div class='row'>{s_gt}{s_ba}{s_lo}{s_md}</div>")

            m_gt = compute_urban_metrics(tok, gt_maps)
            key = f"{split}/{task_names[ttype]}"
            final_report[key] = {}
            print(f"\n--- {key} (Real cmplx={m_gt['eval/complex_bldg_pct']:.1f}%, align={m_gt['eval/road_align_err_deg']:.1f}deg, BCR={m_gt['eval/mean_bcr']:.3f}) ---")
            for mname, mseqs in res_maps.items():
                mg = compute_urban_metrics(tok, mseqs)
                w1 = wasserstein_1d(mg["_areas"], m_gt["_areas"])
                mg.pop("_areas", None)
                mg["eval/area_w1"] = w1
                final_report[key][mname] = mg
                print(
                    f"  {mname:11s} | poly={mg['eval/valid_poly_pct']:5.1f}% | ovlp={mg['eval/bldg_overlap_pct']:4.1f}% "
                    f"| r_hit={mg['eval/road_collision_pct']:4.1f}% | cmplx={mg['eval/complex_bldg_pct']:4.1f}% "
                    f"| align={mg['eval/road_align_err_deg']:4.1f}deg | BCR={mg['eval/mean_bcr']:.3f} | areaW1={w1:.1f}"
                )

    with open(f"{out_dir}/faz5_report.json", "w") as f:
        json.dump(final_report, f, indent=2)
    duel_html = f"""<!doctype html><html><head><meta charset="utf-8"><title>PolisWeave 3-Model Duel</title>
    <style>body{{background:#020617;color:#e2e8f0;font-family:sans-serif;padding:12px}}.row{{display:flex;gap:8px;overflow-x:auto;background:#1e293b;padding:8px;margin-bottom:10px;border-radius:10px}}</style>
    </head><body><h1>PolisWeave — Base-22M vs Looped-10M vs MDLM-20M</h1>{''.join(html_rows)}</body></html>"""
    with open(f"{out_dir}/polisweave_faz5_duel.html", "w") as f:
        f.write(duel_html)
    print(f"\n[TAMAM] Tüm Faz 5 çıktıları hazır -> {out_dir}")


if __name__ == "__main__":
    main()
