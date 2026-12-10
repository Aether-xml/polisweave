import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPoly
import numpy as np
try:
    import onnxruntime as ort
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "onnxruntime"])
    import onnxruntime as ort
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from cities import ARCHETYPES, CITIES, CITY_TO_ID
from dataset import PackedUrbanDataset, build_prefix_packed_mask
from model import PolisConfig, PolisWeaveModel
from tokenizer import GRID_SIZE, PolisTokenizer


def must_find(pat: str) -> str:
    hits = glob.glob(pat, recursive=True)
    assert hits, f"BULUNAMADI: {pat} -> Kaggle'da notebookdbc51b6f21 ciktisini Add Input ile baglayin!"
    return hits[0]


@torch.no_grad()
def measure_nll(model: PolisWeaveModel, ds: PackedUrbanDataset, tok: PolisTokenizer, device: torch.device, is_zeroshot: bool, n_batches: int = 32) -> float:
    model.eval()
    order = ds.epoch_order(0)
    cur = 0
    total_nll, total_toks = 0.0, 0
    mask_dtype = torch.float16 if device.type == "cuda" else torch.float32
    c_start, c_end = tok.tok2id["<CITY_00>"], tok.x_offset

    for _ in range(n_batches):
        if cur >= len(order):
            break
        ids, pos, doc, is_c, cur = ds.pack_batch(order, cur, 6)
        if is_zeroshot:
            # Holdout şehirlerde eğitilmemiş CITY_xx yerine CITY_UNK kullan
            m_city = (ids >= c_start) & (ids < c_end) & is_c
            ids = torch.where(m_city, tok.CITY_UNK, ids)
        ids, pos, doc, is_c = ids.to(device), pos.to(device), doc.to(device), is_c.to(device)
        mask = build_prefix_packed_mask(doc, is_c, dtype=mask_dtype)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            h = model.encode_hidden(ids, pos, mask)
        logits = model.softcap_logits(h[:, :-1, :])
        tgt = ids[:, 1:].long()
        valid = (doc[:, :-1] >= 0) & (doc[:, :-1] == doc[:, 1:]) & (~is_c[:, 1:])
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), torch.where(valid, tgt, -100).reshape(-1), reduction="sum", ignore_index=-100)
        total_nll += float(nll.item())
        total_toks += int(valid.sum().item())
    return total_nll / max(1, total_toks)


def measure_onnx_parity(fp32_path: str, int8_path: str, n_eff: int, ds: PackedUrbanDataset, n_prompts: int = 12):
    sess_f32 = ort.InferenceSession(fp32_path, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(int8_path, providers=["CPUExecutionProvider"])
    order = ds.epoch_order(1)

    kls, top1_matches, max_diffs = [], [], []
    for idx in range(min(n_prompts, len(order))):
        si = int(order[idx])
        st, en = int(ds.offsets[si]), int(ds.offsets[si + 1])
        clen = int(ds.cond_lens[si])
        seq = ds.tokens[st : min(en, st + clen + 42)].astype(np.int64)
        if len(seq) <= clen + 4:
            continue

        # Prefill + 40 adım gerçek decode karşılaştırması (~480 token pozisyonu)
        prompt = seq[:clen]
        C = len(prompt)
        pk_f = np.zeros((n_eff, 1, 2, 1, 64), dtype=np.float32)
        pv_f = np.zeros((n_eff, 1, 2, 1, 64), dtype=np.float32)
        pk_i, pv_i = pk_f.copy(), pv_f.copy()
        bias = np.zeros((1, 1, C, 1 + C), dtype=np.float32)
        bias[:, :, :, 0] = -1e4

        inp_f = {"input_ids": prompt[None, :], "pos_ids": np.arange(C, dtype=np.int64)[None, :], "past_k": pk_f, "past_v": pv_f, "attn_bias": bias}
        inp_i = {"input_ids": prompt[None, :], "pos_ids": np.arange(C, dtype=np.int64)[None, :], "past_k": pk_i, "past_v": pv_i, "attn_bias": bias}
        lf, pk_f, pv_f = sess_f32.run(None, inp_f)
        li, pk_i, pv_i = sess_int8.run(None, inp_i)

        for pos_idx in range(clen, len(seq)):
            # Logit parity
            p_f = np.exp(lf[0] - np.max(lf[0])); p_f /= np.sum(p_f)
            p_i = np.exp(li[0] - np.max(li[0])); p_i /= np.sum(p_i)
            kl = float(np.sum(p_f * (np.log(p_f + 1e-12) - np.log(p_i + 1e-12))))
            kls.append(max(0.0, kl))
            top1_matches.append(int(np.argmax(lf[0]) == np.argmax(li[0])))
            max_diffs.append(float(np.max(np.abs(lf[0] - li[0]))))

            nxt = np.array([[int(seq[pos_idx])]], dtype=np.int64)
            p_id = np.array([[pos_idx]], dtype=np.int64)
            tot_len = pk_f.shape[3] + 1
            db = np.zeros((1, 1, 1, tot_len), dtype=np.float32); db[0, 0, 0, 0] = -1e4
            lf, pk_f, pv_f = sess_f32.run(None, {"input_ids": nxt, "pos_ids": p_id, "past_k": pk_f, "past_v": pv_f, "attn_bias": db})
            li, pk_i, pv_i = sess_int8.run(None, {"input_ids": nxt, "pos_ids": p_id, "past_k": pk_i, "past_v": pv_i, "attn_bias": db})

    return {
        "fp32_mb": round(os.path.getsize(fp32_path) / (1024 * 1024), 2),
        "int8_mb": round(os.path.getsize(int8_path) / (1024 * 1024), 2),
        "n_tokens": len(kls),
        "mean_kl": round(float(np.mean(kls)), 5),
        "p99_kl": round(float(np.percentile(kls, 99)), 5),
        "top1_agree_pct": round(100.0 * float(np.mean(top1_matches)), 2),
        "max_logit_diff": round(float(np.max(max_diffs)), 4),
    }


def generate_onnx_sample(onnx_path: str, tok: PolisTokenizer, city_name: str, n_eff: int = 16, seed: int = 42, temp: float = 0.75):
    rng = np.random.default_rng(seed)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    c_obj = next(c for c in CITIES if c.name == city_name)
    cid = CITY_TO_ID[city_name]
    aid = ARCHETYPES.index(c_obj.archetype)
    prompt = np.array([tok.BOS, tok.tok2id[f"<CITY_{cid:02d}>"], tok.tok2id[f"<ARCH_{aid}>"], tok.COND_START, tok.COND_END, tok.GEN_START], dtype=np.int64)

    C = len(prompt)
    pk = np.zeros((n_eff, 1, 2, 1, 64), dtype=np.float32)
    pv = np.zeros((n_eff, 1, 2, 1, 64), dtype=np.float32)
    bias = np.zeros((1, 1, C, 1 + C), dtype=np.float32); bias[:, :, :, 0] = -1e4
    logits, pk, pv = sess.run(None, {"input_ids": prompt[None, :], "pos_ids": np.arange(C, dtype=np.int64)[None, :], "past_k": pk, "past_v": pv, "attn_bias": bias})

    gen = []
    state, cur_is_road, cur_pts, cur_pos = "OBJ_START", True, 0, C
    x_ids = list(range(tok.x_offset, tok.x_offset + GRID_SIZE))
    y_ids = list(range(tok.y_offset, tok.y_offset + GRID_SIZE))
    all_starts = sorted(list(tok.road_start_ids | tok.bldg_start_ids))

    for _ in range(750):
        if state == "NEED_Y":
            allowed = y_ids
        elif state == "AFTER_Y":
            allowed = list(x_ids)
            if cur_is_road and cur_pts >= 2:
                allowed.append(tok.END_R)
            elif (not cur_is_road) and cur_pts >= 3:
                allowed.append(tok.END_B)
        else:
            allowed = list(all_starts)
            if len(gen) > 12:
                allowed.append(tok.EOS)

        sub = logits[0, allowed] / temp
        p = np.exp(sub - np.max(sub)); p /= np.sum(p)
        order = np.argsort(-p)
        p_sorted = p[order]
        cum = np.cumsum(p_sorted)
        keep_n = int(np.searchsorted(cum, 0.90)) + 1
        p_keep = p_sorted[:keep_n]; p_keep /= np.sum(p_keep)
        nxt = int(allowed[int(order[int(rng.choice(keep_n, p=p_keep))])])
        gen.append(nxt)
        if nxt == tok.EOS:
            break

        if state == "OBJ_START":
            cur_is_road = nxt in tok.road_start_ids; cur_pts = 0; state = "AFTER_Y"
        elif state == "NEED_Y":
            cur_pts += 1; state = "AFTER_Y"
        elif state == "AFTER_Y":
            state = "OBJ_START" if nxt in (tok.END_R, tok.END_B) else "NEED_Y"

        db = np.zeros((1, 1, 1, pk.shape[3] + 1), dtype=np.float32); db[0, 0, 0, 0] = -1e4
        logits, pk, pv = sess.run(None, {"input_ids": np.array([[nxt]], dtype=np.int64), "pos_ids": np.array([[cur_pos]], dtype=np.int64), "past_k": pk, "past_v": pv, "attn_bias": db})
        cur_pos += 1

    return prompt.tolist() + gen


def render_banner_png(onnx_int8: str, tok: PolisTokenizer, out_png: str):
    cities = [("istanbul_historic", "Istanbul Historic"), ("paris", "Paris"), ("manhattan", "Manhattan"), ("tokyo", "Tokyo")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), facecolor="#020617")
    b_cols = {"B_UNK": "#cbd5e1", "B_LOW": "#e2e8f0", "B_MID": "#94a3b8", "B_HIGH": "#64748b", "B_CIV": "#f59e0b"}
    r_cols = {"R_ART": ("#ef4444", 2.2), "R_STR": ("#3b82f6", 1.3), "R_ALY": ("#64748b", 0.8), "R_PTH": ("#10b981", 0.6)}

    sample_summary = {}
    for ax, (cname, label) in zip(axes, cities):
        seq = generate_onnx_sample(onnx_int8, tok, cname, seed=42)
        roads, bldgs = tok.decode_to_objects(seq)
        sample_summary[cname] = {"tokens": len(seq) - 6, "roads": len(roads), "bldgs": len(bldgs)}
        ax.set_facecolor("#0f172a")
        ax.set_xlim(0, 127); ax.set_ylim(0, 127); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1e293b")
        for bcls, pts in bldgs:
            ax.add_patch(MplPoly(pts, closed=True, facecolor=b_cols.get(bcls, "#cbd5e1"), edgecolor="#020617", linewidth=0.4, alpha=0.88))
        for rcls, pts in roads:
            col, lw = r_cols.get(rcls, ("#3b82f6", 1.2))
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=col, linewidth=lw, solid_capstyle="round")
        ax.set_title(f"{label} ({len(roads)}R / {len(bldgs)}B)", color="#f8fafc", fontsize=10, pad=6, fontweight="bold")

    fig.suptitle("PolisWeave — Browser-Native Vector Urban Morphology Generation (INT8 ONNX, Seed=42)", color="#38bdf8", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    plt.savefig(out_png, dpi=160, facecolor="#020617")
    plt.close(fig)
    return sample_summary


def main():
    hf_token = os.environ["HF_TOKEN"]
    api = HfApi(token=hf_token)
    hf_user = api.whoami()["name"]
    hf_data_repo = f"{hf_user}/polisweave-data"
    hf_ckpt_repo = f"{hf_user}/polisweave-checkpoints"

    pub_dir = "/kaggle/working/web_pub"
    os.makedirs(pub_dir, exist_ok=True)
    data_dir = "/tmp/polisweave_memmap"
    os.makedirs(data_dir, exist_ok=True)
    if not os.path.exists(f"{data_dir}/val_tokens.bin"):
        snapshot_download(repo_id=hf_data_repo, repo_type="dataset", local_dir=data_dir, token=hf_token, allow_patterns=["val_*", "test_*", "zeroshot_*", "meta.json"])

    with open(f"{data_dir}/meta.json") as f:
        meta = json.load(f)

    tok = PolisTokenizer(num_cities=len(CITIES), num_archs=len(ARCHETYPES))
    vocab = {
        "vocab_size": tok.vocab_size, "grid_size": GRID_SIZE,
        "x_offset": tok.x_offset, "y_offset": tok.y_offset,
        "BOS": tok.BOS, "EOS": tok.EOS, "PAD": tok.PAD,
        "COND_START": tok.COND_START, "COND_END": tok.COND_END, "GEN_START": tok.GEN_START,
        "CITY_UNK": tok.CITY_UNK, "ARCH_UNK": tok.ARCH_UNK,
        "END_R": tok.END_R, "END_B": tok.END_B, "tokens": tok.tokens,
        "road_start_ids": sorted(list(tok.road_start_ids)), "bldg_start_ids": sorted(list(tok.bldg_start_ids)),
        "cities": [{"name": c.name, "id": CITY_TO_ID[c.name], "arch": c.archetype, "holdout": c.holdout} for c in CITIES],
        "archetypes": {a: i for i, a in enumerate(ARCHETYPES)},
    }
    vocab_p = f"{pub_dir}/tokenizer_vocab.json"
    with open(vocab_p, "w") as f:
        json.dump(vocab, f)

    base_fp32 = must_find("/kaggle/input/**/polisweave_base_22m_fp32.onnx")
    base_int8 = must_find("/kaggle/input/**/polisweave_base_22m_int8.onnx")
    loop_fp32 = must_find("/kaggle/input/**/polisweave_looped_10m_fp32.onnx")
    loop_int8 = must_find("/kaggle/input/**/polisweave_looped_10m_int8.onnx")
    dna_html = must_find("/kaggle/input/**/polisweave_urban_dna.html")
    duel_html = must_find("/kaggle/input/**/polisweave_faz5_duel.html")
    faz5_json = must_find("/kaggle/input/**/faz5_report.json")

    with open(faz5_json) as f:
        faz5 = json.load(f)

    # 1. Exact Param Counts & NLLs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = PackedUrbanDataset(data_dir, "val", seq_len=1280, pad_id=tok.PAD, seed=99)
    test_ds = PackedUrbanDataset(data_dir, "test", seq_len=1280, pad_id=tok.PAD, seed=88)
    zs_ds = PackedUrbanDataset(data_dir, "zeroshot", seq_len=1280, pad_id=tok.PAD, seed=77)

    stats = {"models": {}, "meta": meta}
    configs = [
        ("polisweave-base-22m", PolisConfig(vocab_size=meta["vocab_size"], max_seq_len=1280, d_model=384, n_layers=16, n_loops=1), True),
        ("polisweave-looped-10m", PolisConfig(vocab_size=meta["vocab_size"], max_seq_len=1280, d_model=384, n_layers=16, n_loops=3), True),
        ("polisweave-mdlm-20m", PolisConfig(vocab_size=meta["vocab_size"], max_seq_len=1280, d_model=384, n_layers=16, n_loops=1, mtp_depth=1), False),
    ]
    for rname, cfg, eval_nll in configs:
        ckpt_p = hf_hub_download(repo_id=hf_ckpt_repo, repo_type="model", filename=f"{rname}/best_ema.pt", token=hf_token)
        net = PolisWeaveModel(cfg).to(device)
        net.load_state_dict({k: v.float() for k, v in torch.load(ckpt_p, map_location="cpu", weights_only=False).items()})
        tot_p = sum(p.numel() for p in net.parameters())
        inf_p = sum(p.numel() for n, p in net.named_parameters() if "mtp_heads" not in n)
        pt_mb = round(os.path.getsize(ckpt_p) / (1024 * 1024), 2)
        entry = {"total_params": tot_p, "inf_params": inf_p, "ema_fp16_mb": pt_mb}
        if eval_nll:
            entry["val_nll"] = round(measure_nll(net, val_ds, tok, device, False, 32), 4)
            entry["test_nll"] = round(measure_nll(net, test_ds, tok, device, False, 32), 4)
            entry["zeroshot_unk_nll"] = round(measure_nll(net, zs_ds, tok, device, True, 32), 4)
        stats["models"][rname] = entry
        print(f"[STATS] {rname}: {entry}")

    # 2. ONNX Quantization Parity (PicoLM stili!)
    print("[PARITY] ONNX FP32 vs INT8 olculuyor...")
    stats["onnx"] = {
        "base-22m": measure_onnx_parity(base_fp32, base_int8, 16, val_ds, n_prompts=12),
        "looped-10m": measure_onnx_parity(loop_fp32, loop_int8, 16, val_ds, n_prompts=12),
    }
    print("[ONNX-PARITY]", json.dumps(stats["onnx"], indent=2))

    # 3. Banner & Sample Output
    banner_p = f"{pub_dir}/banner.png"
    sample_out = render_banner_png(base_int8, tok, banner_p)
    stats["banner_samples"] = sample_out
    print("[BANNER] Ornek ciktilar:", sample_out)

    stats_p = f"{pub_dir}/card_stats.json"
    with open(stats_p, "w") as f:
        json.dump(stats, f, indent=2)

    # 4. Sadece Olculen Sayilarla Hugging Face Model Karti Olustur
    b_s = stats["models"]["polisweave-base-22m"]
    l_s = stats["models"]["polisweave-looped-10m"]
    m_s = stats["models"]["polisweave-mdlm-20m"]
    ob = stats["onnx"]["base-22m"]
    ol = stats["onnx"]["looped-10m"]

    # Faz 5 tablo satirlarini otomatik olustur
    duel_rows = []
    for key, m_dict in faz5.items():
        for mname in ("Base-22M", "Looped-10M", "MDLM-20M"):
            v = m_dict[mname]
            duel_rows.append(
                f"| {key} | {mname} | {v['eval/valid_poly_pct']:.1f}% | {v['eval/bldg_overlap_pct']:.1f}% | "
                f"{v['eval/road_collision_pct']:.1f}% | {v['eval/complex_bldg_pct']:.1f}% | "
                f"{v['eval/road_align_err_deg']:.1f}° | {v['eval/mean_bcr']:.3f} | {v['eval/area_w1']:.1f} |"
            )

    card_md = f"""---
language:
- en
license: apache-2.0
tags:
- vector-generation
- urban-morphology
- autoregressive
- discrete-diffusion
- onnx
- from-scratch
- muon
datasets:
- {hf_data_repo}
---

![PolisWeave](assets/banner.png)

# PolisWeave

PolisWeave is a family of small vector urban-morphology transformers trained from scratch on OpenStreetMap/Overture city layouts across 56 global cities (`80,162` metric patches of `192m × 192m` quantized to a `128 × 128` grid; `314,475,790` training tokens). The main release (`polisweave-base-22m`) has **{b_s['total_params']:,}** parameters during training (**{b_s['inf_params']:,}** inference parameters after dropping auxiliary Multi-Token Prediction heads) and is exported to an **{ob['int8_mb']} MB** INT8 ONNX model (`web/polisweave_base_22m_int8.onnx`) for serverless browser generation.

Alongside the base model, this repository includes two controlled 20,000-step architectural challengers trained on the exact same dataset: **`polisweave-looped-10m`** (**{l_s['inf_params']:,}** inference parameters using shared recurrent-depth layers) and **`polisweave-mdlm-20m`** (**{m_s['inf_params']:,}** parameters trained with bidirectional Masked Discrete Diffusion and ReMDM sampling).

This card reports only numbers that were measured. Where something could not be verified or failed (such as the diffusion baseline's parallel coordinate collisions), this card reports it plainly.

- **Interactive Browser Demo (Web / ONNX Runtime Web):** [Live App](https://aether-xml.github.io/polisweave/)
- **Source Code:** [Aether-xml/polisweave](https://github.com/Aether-xml/polisweave)

## Intended use

PolisWeave is built for research on small geometric transformers, vector spatial tokenization, parameter-sharing via looped depth, and autoregressive vs. discrete-diffusion trade-offs on 2D coordinates. **It is not suitable for real-world urban planning, architecture, civil engineering, navigation, or cadastral/property surveys.** Generated layouts are synthetic abstractions quantized at `~1.51m` resolution and have non-zero road collisions and simplified geometries.

## Usage (ONNX INT8 in Python)

The exported INT8 ONNX file runs on CPU with KV-cache and a finite-state grammar mask (`src/publish_web_assets.py` / `docs/index.html`). To reproduce the banner generation for `istanbul_historic` (seed 42, temperature 0.75, top-p 0.90):

```python
import json, numpy as np, onnxruntime as ort
from huggingface_hub import hf_hub_download

repo = "{hf_ckpt_repo}"
onnx_p = hf_hub_download(repo, "web/polisweave_base_22m_int8.onnx")
vocab = json.load(open(hf_hub_download(repo, "web/tokenizer_vocab.json")))
sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])

cid = next(c["id"] for c in vocab["cities"] if c["name"] == "istanbul_historic")
prompt = np.array([
    vocab["BOS"],
    vocab["tokens"].index(f"<CITY_{{cid:02d}}>"),
    vocab["tokens"].index("<ARCH_0>"),
    vocab["COND_START"], vocab["COND_END"], vocab["GEN_START"],
], dtype=np.int64)
# See src/publish_web_assets.py::generate_onnx_sample for the full KV-cache + grammar loop.
```

Measured output of `generate_onnx_sample(..., seed=42)` on the 4 banner cities (CPU, `onnxruntime`, `polisweave_base_22m_int8.onnx`):
- `istanbul_historic`: {sample_out['istanbul_historic']['tokens']} generated tokens → {sample_out['istanbul_historic']['roads']} road strokes, {sample_out['istanbul_historic']['bldgs']} buildings
- `paris`: {sample_out['paris']['tokens']} generated tokens → {sample_out['paris']['roads']} road strokes, {sample_out['paris']['bldgs']} buildings
- `manhattan`: {sample_out['manhattan']['tokens']} generated tokens → {sample_out['manhattan']['roads']} road strokes, {sample_out['manhattan']['bldgs']} buildings
- `tokyo`: {sample_out['tokyo']['tokens']} generated tokens → {sample_out['tokyo']['roads']} road strokes, {sample_out['tokyo']['bldgs']} buildings

## Model details

All models share the same custom vocabulary (**{tok.vocab_size} tokens**): 13 control tokens (`<PAD>`, `<BOS>`, `<EOS>`, `<MASK>`, Prefix-LM boundaries, `<REF_PATCH>`, `<TARGET_PATCH>`), 4 road classes (`R_ART`, `R_STR`, `R_ALY`, `R_PTH`), 5 building height/type classes (`B_UNK`, `B_LOW`, `B_MID`, `B_HIGH`, `B_CIV`), 6 urban archetypes, 56 city tokens, 128 X coordinates (`<X_0..127>`), and 128 Y coordinates (`<Y_0..127>`). Separating X and Y into disjoint token ID ranges allows a deterministic finite-state grammar mask during inference.

| Variant | Training Params | Inference Params | Structure | Objective |
|---|---:|---:|---|---|
| `polisweave-base-22m` | {b_s['total_params']:,} | {b_s['inf_params']:,} | 16L, d=384, GQA 6:2, d_ff=1152 (ReLU²), U-Net x0 skips, Value Embeddings, QK-Norm, FP32 logit softcap (30) | Prefix-LM (bidirectional cond + causal gen) + MTP (depth 3) |
| `polisweave-looped-10m` | {l_s['total_params']:,} | {l_s['inf_params']:,} | 2 prelude + 4 shared layers × 3 loops (with step embeddings) + 2 coda (16 effective layers) | Prefix-LM + MTP (depth 3) |
| `polisweave-mdlm-20m` | {m_s['total_params']:,} | {m_s['inf_params']:,} | Same 16L backbone as `base-22m`, without MTP heads | Continuous-time Masked Discrete Diffusion (SUBS, `1/(t+0.05)`) + ReMDM sampling (`48` steps, `remask=0.12`, FP64 Gumbel-max) |

## Training data, splits, and provenance

Vector geometries were extracted via `overturemaps` STAC spatial queries from **Overture Maps Release `2026-11-18.0`** across 56 urban core bounding boxes (`4.5km–9.0km` wide), projected to each city's local metric UTM EPSG zone, sliced into `192m × 192m` tiles (`144m` stride), and filtered to require `≥ 2` road strokes, `≥ 5` buildings, total road length `≥ 120m`, and `0.03 ≤ BCR ≤ 0.78`. Road segments of identical class were topologically merged across degree-2 junctions with turn angles `≤ 35°` and simplified with Douglas-Peucker (`ε = 1.2m`). Building polygons (`≥ 16 m²`) were simplified (`ε = 0.8m`), oriented counter-clockwise, rotated to start at minimal `(y, x)`, and snapped to `[0, 127]`.

To prevent spatial leakage across overlapping tiles, each of the 51 training cities was partitioned using `2×2` macro-checkerboard blocks (`85%` train, `7.5%` val, `7.5%` test), while **5 entire cities (`bursa`, `lisbon`, `bologna`, `kyoto`, `chicago`) were held out completely** as a zero-shot split. Training sequences were packed with `8×` D4 dihedral symmetries across 4 interactive tasks (`30%` Unconditional, `25%` 2-Reference In-Context Style Transfer, `25%` Urban Infilling, `20%` Roads→Buildings).

| Split | Raw Patches | Packed Samples | Packed Tokens | Notes |
|---|---:|---:|---:|---|
| `train` | 64,864 | {meta['splits']['train']['samples']:,} | {meta['splits']['train']['tokens']:,} | 51 cities, 8× D4 + task mix; city ID masked to `<CITY_UNK>` 50% of the time |
| `val` | 5,428 | {meta['splits']['val']['samples']:,} | {meta['splits']['val']['tokens']:,} | Spatial checkerboard holdout across the 51 training cities |
| `test` | 5,367 | {meta['splits']['test']['samples']:,} | {meta['splits']['test']['tokens']:,} | Spatial checkerboard holdout across the 51 training cities |
| `zeroshot` | 4,503 | {meta['splits']['zeroshot']['samples']:,} | {meta['splits']['zeroshot']['tokens']:,} | 5 held-out cities unseen during training |

### Provenance and licenses of the training data

**The data originates from Overture Maps Foundation (`2026-11-18.0`), which aggregates multiple upstream open geospatial datasets with distinct license terms.**
- **Overture Transportation (`theme=transportation/type=segment`):** Derived predominantly from OpenStreetMap contributors and distributed under the **ODbL 1.0** license (share-alike terms apply to ODbL-derived vector databases).
- **Overture Buildings (`theme=buildings/type=building`):** Combines OpenStreetMap (ODbL), Microsoft Building Footprints (ODbL), Google Open Buildings (CC-BY-4.0 / ODbL), Esri Community Maps, and regional open data under Overture's mixed theme licensing.
- Users redistributing the dataset or derived outputs commercially should verify ODbL / CC-BY-4.0 obligations directly against Overture Maps `2026-11-18.0` data documentation.

## Training procedure

All three runs used identical sequence packing (`seq_len = 1280`, greedy sample packing with per-document RoPE position resets and `<PAD>`-safe attention masks), `2× NVIDIA T4` GPUs (`fp16` mixed precision via `torch.amp.GradScaler`), micro-batch `8`, gradient accumulation `3` (`48` packed rows per step), **Muon** (`lr=0.015` for Base/MDLM, `0.012` for Looped; `momentum=0.95`, `weight_decay=0.02`, 5-step Newton-Schulz executed in `fp32`) on 2D hidden weights, and **AdamW** (`lr=1.5e-3`, `wd=0.01`) on embeddings, scalar gates, norms, and MTP heads, with cosine decay over `20,000` steps (`400` warmup) and EMA (`0.999`).

| Run | Hardware & Time | Tokens Processed | Gradient Spike Skips (`gnorm=inf`) | Final Val / Zero-Shot Loss |
|---|---|---|---|---|
| `polisweave-base-22m` | 2× T4 (Kaggle), 9.73h (`35,035.8s`) | 904.7M | 2 (`step 12332`, `18707`) | **{b_s['val_nll']:.4f}** val NLL / **{b_s['test_nll']:.4f}** test NLL / **{b_s['zeroshot_unk_nll']:.4f}** zeroshot NLL (`<CITY_UNK>`) |
| `polisweave-looped-10m` | 2× T4 (Kaggle), 9.46h (`34,051.5s`) | 904.7M | 3 (`step 14001`, `16012`, `16293`) | {l_s['val_nll']:.4f} val NLL / {l_s['test_nll']:.4f} test NLL / {l_s['zeroshot_unk_nll']:.4f} zeroshot NLL (`<CITY_UNK>`) |
| `polisweave-mdlm-20m` | 2× T4 (Kaggle), 8.99h (`32,374.3s`) | 920.1M | 4 (`step 10559`, `13066`, `16010`, `18584`) | `2.4632` val masked-CE / `2.2810` zs masked-CE *(not directly comparable to causal NLL)* |

## Evaluation

### Token NLL (nats/token, 32 packed batches)

Measured on held-out spatial blocks (`val`, `test`) and unseen cities (`zeroshot` with `<CITY_UNK>`).

| Model | `val` NLL | `test` NLL | `zeroshot` (`<CITY_UNK>`) NLL |
|---|---:|---:|---:|
| `polisweave-base-22m` | **{b_s['val_nll']:.4f}** | **{b_s['test_nll']:.4f}** | **{b_s['zeroshot_unk_nll']:.4f}** |
| `polisweave-looped-10m` | {l_s['val_nll']:.4f} | {l_s['test_nll']:.4f} | {l_s['zeroshot_unk_nll']:.4f} |

### Urban Morphology & Geometry Benchmark (`n = 20` maps per split/task, `480` maps total)

Metrics: `poly` = valid non-self-intersecting polygon %; `ovlp` = building-building overlap `> 8%` area (↓); `r_hit` = buildings intersecting road centerlines (↓); `cmplx` = buildings with `≥ 5` vertices; `align` = median angular error vs nearest road tangent `mod 90°` (↓); `BCR` = building coverage ratio; `areaW1` = 1D Wasserstein distance on building areas vs ground truth (↓). Decoding: AR models `temp=0.75, top_p=0.90, max_new_tokens=940` with grammar mask; MDLM `48` ReMDM steps (`remask=0.12`, `temp=0.78`) without grammar mask.

| Split / Task | Model | Poly % ↑ | Overlap % ↓ | Road Hit % ↓ | Complex % | Align Err ↓ | BCR | Area W1 ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(duel_rows)}

- **Autoregressive Prefix-LM beats parallel Discrete Diffusion on collision avoidance:** `MDLM-20M` suffers `23.2%–50.5%` building-building overlap and `23.8%–55.6%` road collisions (visible as horizontal coordinate jumps in `web/polisweave_faz5_duel.html`) because factorized parallel sampling chooses independent coordinates without conditioning on concurrent objects' placements in the same step.
- **Looped recurrent depth matches or beats 2× parameter count on geometric constraints:** Despite half the inference parameters (`10.41M` vs `20.64M`) and slightly higher NLL (`+0.020` nats), `PolisWeave-Looped-10M` achieved lower building overlap on **7 of 8** benchmarks and lower road collisions on **6 of 8** benchmarks.
- **Note on sample size:** `n = 20` maps per cell is a relatively small geometric probe, not a full-corpus evaluation; individual `areaW1` cells exhibit sampling variance (e.g., `25.5` to `111.8`).
- **Attention probing (1 `istanbul_beyoglu` `Roads→Buildings` sample):** `Layer 0 Head 1` allocated **51.6%** of building-token attention mass directly to prompt road tokens (`Layer 7 Head 1`: 42.4%, `Layer 0 Head 5`: 38.2%, `Layer 10 Head 0`: 38.0%).

## ONNX export & quantization parity

Measured on CPU (`onnxruntime`, opset 17, KV-cache wrapper `src/export_onnx.py`) against the exported FP32 ONNX graph across **{ob['n_tokens']}** real decode steps from 12 `val` prompts (`max_logit_diff` between PyTorch and ONNX FP32 was `0.0000` on the initial test probe).

| Model | FP32 Size | INT8 Size | Mean KL (INT8 \\|\\| FP32) | 99th-pct KL | Top-1 Token Agreement | Max Logit Diff |
|---|---:|---:|---:|---:|---:|---:|
| `polisweave-base-22m` | {ob['fp32_mb']} MB | **{ob['int8_mb']} MB** | {ob['mean_kl']} | {ob['p99_kl']} | **{ob['top1_agree_pct']}%** | {ob['max_logit_diff']} |
| `polisweave-looped-10m` | {ol['fp32_mb']} MB | {ol['int8_mb']} MB | {ol['mean_kl']} | {ol['p99_kl']} | {ol['top1_agree_pct']}% | {ol['max_logit_diff']} |

*Note on Looped ONNX INT8 size:* Dynamic quantization of the unrolled 3-loop graph in `onnxruntime` duplicated shared weight tensors across loop nodes, expanding the INT8 file to `{ol['int8_mb']} MB` compared to `{ob['int8_mb']} MB` for `base-22m`. For browser deployment, `polisweave_base_22m_int8.onnx` is therefore recommended.

## Limitations

1. **Geometric simplification & rectangular bias:** Preprocessing (`Douglas-Peucker ε = 0.8m` and `~1.51m` grid quantization) and `20,000`-step training produce simpler shapes than real maps (`7.3%–19.0%` buildings with `≥ 5` vertices vs. `31.1%–45.7%` in ground truth). Complex L/U-shaped courtyards and chamfered corners are under-represented.
2. **Non-zero collisions & repetition:** Even the best models produce `0.8%–6.2%` overlapping buildings and `5.5%–16.1%` road-centerline touches (`r_hit`). Autoregressive sampling can still enter low-entropy row-house repetition loops on grid streets.
3. **Untrained zero-shot city IDs:** The 5 held-out cities (`bursa`, `lisbon`, `bologna`, `kyoto`, `chicago`) have token slots `<CITY_05>`, `<CITY_16>`, `<CITY_24>`, `<CITY_26>`, `<CITY_35>` in the tokenizer whose embeddings received **zero gradient updates** during training. Inference on unseen cities **must** pass `<CITY_UNK>` (or use 2-reference In-Context prompting).
4. **Fixed metric window:** The model only generates isolated `192m × 192m` tiles and does not support multi-kilometer continuous tiling or street-name / land-use attributes beyond the 4 road and 5 building classes.
5. **Diffusion failure mode:** As documented above, `polisweave-mdlm-20m` is released strictly as a negative/comparative research artifact and should not be used for generation.

## Files

| File | Size | Content |
|---|---|---|
| `polisweave-base-22m/best_ema.pt` | {b_s['ema_fp16_mb']} MB | EMA fp16 PyTorch weights (`base-22m`, recommended checkpoint) |
| `polisweave-looped-10m/best_ema.pt` | {l_s['ema_fp16_mb']} MB | EMA fp16 PyTorch weights (`looped-10m`) |
| `polisweave-mdlm-20m/best_ema.pt` | {m_s['ema_fp16_mb']} MB | EMA fp16 PyTorch weights (`mdlm-20m`, research baseline) |
| `web/polisweave_base_22m_int8.onnx` | {ob['int8_mb']} MB | Quantized INT8 ONNX model for browser (`onnxruntime-web`) |
| `web/tokenizer_vocab.json` | small | Tokenizer vocabulary & city/archetype ID map |
| `web/polisweave_urban_dna.html` | small | Interactive 56-city t-SNE/PCA representation map |
| `web/polisweave_faz5_duel.html` | small | Side-by-side SVG visual comparisons (`n=2` per task) |
| `web/faz5_report.json`, `web/card_stats.json` | small | Raw quantitative outputs behind all tables in this card |
| `assets/banner.png` | small | Header image generated by `polisweave_base_22m_int8.onnx` |

## License and citation

Code, model weights, and this card are released under the **Apache License 2.0**. Upstream training data derives from Overture Maps Foundation (`2026-11-18.0`, ODbL 1.0 / CC-BY-4.0); users redistributing or using the outputs commercially must ensure compliance with upstream geospatial licenses.

```bibtex
@misc{{polisweave_2026,
  title  = {{PolisWeave: Browser-Native Vector Urban Morphology Generation}},
  author = {{aethertp}},
  year   = {{2026}},
  url    = {{https://huggingface.co/{hf_ckpt_repo}}}
}}
```
"""

    card_p = f"{pub_dir}/README.md"
    with open(card_p, "w") as f:
        f.write(card_md)

    uploads = {
        "README.md": card_p,
        "assets/banner.png": banner_p,
        "web/tokenizer_vocab.json": vocab_p,
        "web/card_stats.json": stats_p,
        "web/polisweave_base_22m_int8.onnx": base_int8,
        "web/polisweave_urban_dna.html": dna_html,
        "web/polisweave_faz5_duel.html": duel_html,
        "web/faz5_report.json": faz5_json,
    }
    for repo_path, local_path in uploads.items():
        print(f"[UPLOAD] {repo_path}...")
        api.upload_file(path_or_fileobj=local_path, path_in_repo=repo_path, repo_id=hf_ckpt_repo, repo_type="model")

    print(f"\n[TAMAM] PicoLM-V4 standardinda Model Karti & Web Varliklari yayinlandi -> https://huggingface.co/{hf_ckpt_repo}")


if __name__ == "__main__":
    main()
