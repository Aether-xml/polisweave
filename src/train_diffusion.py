import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["WANDB_SILENT"] = "true"

import argparse
import copy
import json
import math
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from torch.nn.parallel import DistributedDataParallel as DDP

from cities import ARCHETYPES, CITY_TO_ID
from dataset import PackedUrbanDataset
from eval_urban import compute_urban_metrics
from model import PolisConfig, PolisWeaveModel
from muon import Muon
from tokenizer import PolisTokenizer


def setup_ddp():
    if "RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return True, int(os.environ["RANK"]), local_rank, int(os.environ["WORLD_SIZE"])
    return False, 0, 0, 1


def get_lr_mult(step: int, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if step >= max_steps:
        return 0.1
    prog = (step - warmup) / max(1, max_steps - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


def build_bidir_packed_mask(doc_ids: torch.Tensor, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Tüm doc içi tokenlara çift yönlü tam erişim + <PAD> NaN korumalı köşegen."""
    B, S = doc_ids.shape
    device = doc_ids.device
    same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & (doc_ids.unsqueeze(2) >= 0)
    pad_diag = (doc_ids.unsqueeze(2) < 0) & torch.eye(S, device=device, dtype=torch.bool).unsqueeze(0)
    allow = same_doc | pad_diag
    bias = torch.zeros(allow.shape, device=device, dtype=dtype)
    bias.masked_fill_(~allow, -1e4)
    return bias.unsqueeze(1)


def pack_diffusion_batch(ds: PackedUrbanDataset, order: np.ndarray, cursor: int, batch_size: int, eos_id: int, rng: np.random.Generator, is_train: bool):
    """<EOS> kuyruk artırımı ile değişken uzunluklu şehir tuvali öğretir."""
    S, B = ds.seq_len, batch_size
    ids_b = np.full((B, S), ds.pad_id, dtype=np.int64)
    pos_b = np.zeros((B, S), dtype=np.int64)
    doc_b = np.full((B, S), -1, dtype=np.int32)
    cond_b = np.zeros((B, S), dtype=bool)

    cur = cursor
    for b in range(B):
        fill, doc_idx = 0, 0
        while cur < len(order):
            si = int(order[cur])
            st, en = int(ds.offsets[si]), int(ds.offsets[si + 1])
            slen = en - st
            if slen > S:
                cur += 1
                continue
            extra_eos = int(rng.integers(0, 96)) if (is_train and rng.random() < 0.6) else 0
            if fill > 0 and fill + slen > S:
                break
            slen_eff = min(S - fill, slen + extra_eos)
            clen = int(ds.cond_lens[si])
            ids_b[b, fill : fill + slen] = ds.tokens[st:en]
            if slen_eff > slen:
                ids_b[b, fill + slen : fill + slen_eff] = eos_id
            pos_b[b, fill : fill + slen_eff] = np.arange(slen_eff, dtype=np.int64)
            doc_b[b, fill : fill + slen_eff] = doc_idx
            cond_b[b, fill : fill + clen] = True
            fill += slen_eff
            doc_idx += 1
            cur += 1
            if S - fill < 64 or doc_idx >= 31:
                break
    return (
        torch.from_numpy(ids_b),
        torch.from_numpy(pos_b),
        torch.from_numpy(doc_b),
        torch.from_numpy(cond_b),
        cur,
    )


class DiffusionWrapper(nn.Module):
    """DDP gradient senkronizasyonunu koruyarak PolisWeaveModel üzerinden MDLM kaybı hesaplar."""
    def __init__(self, net: PolisWeaveModel, mask_id: int, pad_id: int):
        super().__init__()
        self.net = net
        self.mask_id = mask_id
        self.pad_id = pad_id

    def forward(self, x0, pos_ids, doc_ids, is_cond, attn_mask):
        B, S = x0.shape
        device = x0.device
        # Düşük varyanslı tabakalı gürültü örneklemesi t in [0.03, 1.0]
        u_doc = torch.rand((B, 32), device=device)
        u_doc[:, 0] = (torch.arange(B, device=device, dtype=torch.float32) + torch.rand(B, device=device)) / B
        t_tok = 0.03 + 0.97 * u_doc.gather(1, doc_ids.clamp(min=0, max=31))

        can_mask = (doc_ids >= 0) & (~is_cond)
        is_masked = can_mask & (torch.rand_like(t_tok) < t_tok)
        xt = torch.where(is_masked, self.mask_id, x0)

        h = self.net.encode_hidden(xt, pos_ids, attn_mask)
        logits = self.net.softcap_logits(h)
        logits[..., self.mask_id] = -1e4
        logits[..., self.pad_id] = -1e4

        ce = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            torch.where(is_masked, x0, -100).reshape(-1),
            reduction="none",
            ignore_index=-100,
        ).view(B, S)

        if is_masked.any():
            w = 1.0 / (t_tok + 0.05)
            nelbo_loss = (ce * w)[is_masked].sum() / w[is_masked].sum().clamp(min=1.0)
            raw_ce = ce[is_masked].mean().detach()
        else:
            nelbo_loss = ce.sum() * 0.0
            raw_ce = nelbo_loss.detach()
        return nelbo_loss, raw_ce


@torch.no_grad()
def generate_diffusion_remdm(
    net: PolisWeaveModel,
    tok: PolisTokenizer,
    prompt_ids: list,
    device: torch.device,
    gen_len: int = 480,
    steps: int = 48,
    temperature: float = 0.85,
    remask_frac: float = 0.12,
):
    """
    ReMDM (NeurIPS 2025) Geri-Maskelemeli Ayrık Difüzyon Örnekleyici +
    Zheng et al. (ICLR 2025) FP64 Gumbel-Max hassasiyet koruması.
    """
    net.eval()
    cond_len = len(prompt_ids)
    L = min(net.cfg.max_seq_len - 2, cond_len + gen_len)
    gen_len = L - cond_len

    x = torch.full((1, L), tok.MASK, dtype=torch.long, device=device)
    x[0, :cond_len] = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    pos = torch.arange(L, dtype=torch.long, device=device).unsqueeze(0)

    for s in range(steps):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            h = net.encode_hidden(x, pos, attn_mask=None)
            logits = net.softcap_logits(h)

        # FP64 hassasiyetinde log_softmax + Gumbel-max (ICLR 2025 precision fix)
        g_logits = logits[0, cond_len:].double()
        g_logits[:, tok.MASK] = -1e9
        g_logits[:, tok.PAD] = -1e9
        log_probs = F.log_softmax(g_logits / max(1e-4, temperature), dim=-1)
        probs = log_probs.exp()

        u = torch.rand_like(log_probs).clamp(1e-12, 1.0 - 1e-12)
        gumbel = -torch.log(-torch.log(u))
        cand = (log_probs + gumbel).argmax(dim=-1)
        cand_conf = probs.gather(-1, cand.unsqueeze(-1)).squeeze(-1)

        cur_gen = x[0, cond_len:]

        # ReMDM: orta adımlarda en düşük güvenli eski tokenların %12'sini tekrar maskele ve düzelt
        t_frac = (s + 1) / steps
        if 0.15 < t_frac < 0.85:
            unmasked_idx = torch.nonzero(cur_gen != tok.MASK, as_tuple=False).squeeze(-1)
            n_remask = int(len(unmasked_idx) * remask_frac)
            if n_remask > 0:
                cur_conf = probs[unmasked_idx].gather(-1, cur_gen[unmasked_idx].unsqueeze(-1)).squeeze(-1)
                low_pos = unmasked_idx[torch.topk(cur_conf, n_remask, largest=False).indices]
                cur_gen[low_pos] = tok.MASK

        target_unmasked = gen_len if (s == steps - 1) else int(round(gen_len * t_frac))
        already_unmasked = int((cur_gen != tok.MASK).sum().item())
        need = max(0, target_unmasked - already_unmasked)

        masked_idx = torch.nonzero(cur_gen == tok.MASK, as_tuple=False).squeeze(-1)
        if len(masked_idx) > 0 and need > 0:
            if need >= len(masked_idx) or s == steps - 1:
                cur_gen[masked_idx] = cand[masked_idx]
            else:
                pick = masked_idx[torch.topk(cand_conf[masked_idx], need, largest=True).indices]
                cur_gen[pick] = cand[pick]

    out_gen = x[0, cond_len:].tolist()
    if tok.EOS in out_gen:
        out_gen = out_gen[: out_gen.index(tok.EOS) + 1]
    return prompt_ids + out_gen


@torch.no_grad()
def evaluate_val_diff(wrapper: DiffusionWrapper, ds: PackedUrbanDataset, device: torch.device, eos_id: int, n_batches: int = 16, batch_size: int = 8):
    wrapper.eval()
    order = ds.epoch_order(0)
    rng = np.random.default_rng(123)
    cur, losses = 0, []
    mask_dtype = torch.float16 if device.type == "cuda" else torch.float32
    for _ in range(n_batches):
        if cur >= len(order):
            break
        ids, pos, doc, is_c, cur = pack_diffusion_batch(ds, order, cur, batch_size, eos_id, rng, is_train=False)
        ids, pos, doc, is_c = ids.to(device), pos.to(device), doc.to(device), is_c.to(device)
        mask = build_bidir_packed_mask(doc, dtype=mask_dtype)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _, raw_ce = wrapper(ids, pos, doc, is_c, mask)
        losses.append(float(raw_ce.item()))
    wrapper.train()
    return float(np.mean(losses)) if losses else 99.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, default="polisweave-mdlm-20m")
    p.add_argument("--data_dir", type=str, default="/tmp/polisweave_memmap")
    p.add_argument("--ckpt_dir", type=str, default="/tmp/checkpoints")
    p.add_argument("--resume_hf", action="store_true")
    p.add_argument("--max_steps", type=int, default=20000)
    p.add_argument("--warmup_steps", type=int, default=400)
    p.add_argument("--seq_len", type=int, default=1280)
    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=3)
    p.add_argument("--muon_lr", type=float, default=0.015)
    p.add_argument("--adam_lr", type=float, default=1.5e-3)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--save_every", type=int, default=2500)
    p.add_argument("--time_budget_hours", type=float, default=11.15)
    args = p.parse_args()

    is_ddp, rank, local_rank, world = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = (rank == 0)
    t_boot = time.time()
    mask_dtype = torch.float16 if device.type == "cuda" else torch.float32

    hf_token = os.environ.get("HF_TOKEN", "")
    api = HfApi(token=hf_token) if (is_main and hf_token) else None
    hf_user = api.whoami()["name"] if api else ""
    hf_data_repo = f"{hf_user}/polisweave-data" if hf_user else ""
    hf_ckpt_repo = f"{hf_user}/polisweave-checkpoints" if hf_user else ""

    if is_main:
        os.makedirs(args.data_dir, exist_ok=True)
        os.makedirs(args.ckpt_dir, exist_ok=True)
        os.makedirs("/kaggle/working/best_models", exist_ok=True)
        if hf_data_repo and not os.path.exists(f"{args.data_dir}/train_tokens.bin"):
            snapshot_download(repo_id=hf_data_repo, repo_type="dataset", local_dir=args.data_dir, token=hf_token, allow_patterns=["*.bin", "*.npy", "meta.json"])

    if is_ddp:
        dist.barrier()

    with open(f"{args.data_dir}/meta.json") as f:
        meta = json.load(f)

    tok = PolisTokenizer(num_cities=len(CITY_TO_ID), num_archs=len(ARCHETYPES))
    cfg = PolisConfig(vocab_size=meta["vocab_size"], max_seq_len=args.seq_len, d_model=384, n_layers=16, n_loops=1, mtp_depth=1)

    torch.manual_seed(42 + rank)
    raw_net = PolisWeaveModel(cfg).to(device)
    ema_net = copy.deepcopy(raw_net).eval() if is_main else None
    wrapper = DiffusionWrapper(raw_net, tok.MASK, tok.PAD)

    if is_main:
        n_p = sum(param.numel() for param in raw_net.parameters())
        print(f"[MDLM] {args.run_name}: {n_p/1e6:.2f}M param | world={world}")

    muon_params, adam_params, seen = [], [], set()
    for name, param in raw_net.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim == 2 and ("tok_emb" not in name) and ("ve_emb" not in name) and ("lm_head" not in name):
            muon_params.append(param)
        else:
            adam_params.append(param)

    opt_muon = Muon(muon_params, lr=args.muon_lr, momentum=0.95, weight_decay=0.02)
    opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_step, epoch, cursor, best_val, tokens_seen = 0, 0, 0, 99.0, 0
    ckpt_local = f"{args.ckpt_dir}/{args.run_name}_latest.pt"

    if args.resume_hf and is_main and hf_ckpt_repo:
        try:
            dl = hf_hub_download(repo_id=hf_ckpt_repo, repo_type="model", filename=f"{args.run_name}/latest.pt", token=hf_token, local_dir=args.ckpt_dir)
            os.replace(dl, ckpt_local)
        except Exception as e:
            print(f"[RESUME] Yeni difüzyon başlangıcı ({e})")

    if is_ddp:
        dist.barrier()

    if os.path.exists(ckpt_local):
        ckpt = torch.load(ckpt_local, map_location=device, weights_only=False)
        raw_net.load_state_dict(ckpt["model"])
        if is_main and "ema" in ckpt:
            ema_net.load_state_dict({k: v.float() for k, v in ckpt["ema"].items()})
        opt_muon.load_state_dict(ckpt["opt_muon"])
        opt_adam.load_state_dict(ckpt["opt_adam"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step, epoch, cursor = int(ckpt["step"]), int(ckpt["epoch"]), int(ckpt["cursor"])
        best_val, tokens_seen = float(ckpt["best_val"]), int(ckpt.get("tokens_seen", 0))
        if is_main:
            print(f"[RESUME] Adım {start_step} | epoch={epoch} cursor={cursor}")

    ddp_model = DDP(wrapper, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else wrapper
    train_ds = PackedUrbanDataset(args.data_dir, "train", seq_len=args.seq_len, pad_id=tok.PAD, seed=42)
    val_ds = PackedUrbanDataset(args.data_dir, "val", seq_len=args.seq_len, pad_id=tok.PAD, seed=99)
    zs_ds = PackedUrbanDataset(args.data_dir, "zeroshot", seq_len=args.seq_len, pad_id=tok.PAD, seed=77)

    wandb_run = None
    if is_main and os.environ.get("WANDB_API_KEY"):
        import wandb
        wandb_run = wandb.init(project="polisweave", name=args.run_name, id=args.run_name, resume="allow", config=vars(args))

    upload_thread = None

    def save_checkpoint(step_now, ep_now, cur_now, b_val, t_seen, is_best=False):
        nonlocal upload_thread
        if not is_main:
            return
        if upload_thread is not None and upload_thread.is_alive():
            upload_thread.join()
        tmp_p = f"{args.ckpt_dir}/{args.run_name}_tmp.pt"
        ema_half = {k: v.half() for k, v in ema_net.state_dict().items()}
        torch.save({
            "model": raw_net.state_dict(), "ema": ema_half,
            "opt_muon": opt_muon.state_dict(), "opt_adam": opt_adam.state_dict(), "scaler": scaler.state_dict(),
            "step": step_now, "epoch": ep_now, "cursor": cur_now, "best_val": b_val, "tokens_seen": t_seen, "cfg": vars(cfg),
        }, tmp_p)
        os.replace(tmp_p, ckpt_local)
        best_p = f"/kaggle/working/best_models/{args.run_name}_best_ema.pt"
        if is_best:
            torch.save(ema_half, best_p)

        if api and hf_ckpt_repo:
            def _bg():
                try:
                    api.upload_file(path_or_fileobj=ckpt_local, path_in_repo=f"{args.run_name}/latest.pt", repo_id=hf_ckpt_repo, repo_type="model")
                    if is_best and os.path.exists(best_p):
                        api.upload_file(path_or_fileobj=best_p, path_in_repo=f"{args.run_name}/best_ema.pt", repo_id=hf_ckpt_repo, repo_type="model")
                    api.super_squash_history(repo_id=hf_ckpt_repo, repo_type="model", branch="main", commit_message="Auto-squash LFS")
                except Exception as exc:
                    print(f"[HF WARN] {exc}")
            upload_thread = threading.Thread(target=_bg, daemon=True)
            upload_thread.start()

    order = train_ds.epoch_order(epoch)
    np_rng = np.random.default_rng(1000 + rank)
    ddp_model.train()
    t_log = time.time()
    loss_acc, n_acc, tok_acc = 0.0, 0, 0

    for step in range(start_step, args.max_steps):
        mult = get_lr_mult(step, args.warmup_steps, args.max_steps)
        for g in opt_muon.param_groups:
            g["lr"] = args.muon_lr * mult
        for g in opt_adam.param_groups:
            g["lr"] = args.adam_lr * mult

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        step_ce = 0.0

        for micro in range(args.grad_accum):
            if cursor + args.micro_batch * world * 3 >= len(order):
                epoch += 1
                order = train_ds.epoch_order(epoch)
                cursor = 0
            local_cur = cursor
            for r_i in range(world):
                b_res = pack_diffusion_batch(train_ds, order, local_cur, args.micro_batch, tok.EOS, np_rng, is_train=True)
                local_cur = b_res[4]
                if r_i == rank:
                    ids, pos, doc, is_c = b_res[:4]
            cursor = local_cur

            ids, pos, doc, is_c = ids.to(device, non_blocking=True), pos.to(device, non_blocking=True), doc.to(device, non_blocking=True), is_c.to(device, non_blocking=True)
            mask = build_bidir_packed_mask(doc, dtype=mask_dtype)
            nt = int((doc >= 0).sum().item()) * world
            tok_acc += nt
            tokens_seen += nt

            sync_ctx = ddp_model.no_sync() if (is_ddp and micro < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    loss, raw_ce = ddp_model(ids, pos, doc, is_c, mask)
                    loss_scaled = loss / args.grad_accum
                scaler.scale(loss_scaled).backward()
                step_ce += float(raw_ce.item()) / args.grad_accum

        scaler.unscale_(opt_muon)
        scaler.unscale_(opt_adam)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_net.parameters(), 1.0).item())

        if (not math.isfinite(step_ce)) or (not math.isfinite(grad_norm)) or (step > 80 and grad_norm > 20.0):
            scaler.update()
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            if is_main:
                print(f"[SPIKE-GUARD] step={step} atlandi (ce={step_ce:.3f}, gnorm={grad_norm:.2f})")
            continue

        scaler.step(opt_muon)
        scaler.step(opt_adam)
        scaler.update()

        if is_main:
            with torch.no_grad():
                for p_ema, p_raw in zip(ema_net.parameters(), raw_net.parameters()):
                    p_ema.data.lerp_(p_raw.data, 0.001)

        loss_acc += step_ce
        n_acc += 1

        if is_main and (step + 1) % 50 == 0:
            dt = max(1e-3, time.time() - t_log)
            avg_l = loss_acc / max(1, n_acc)
            tok_s = tok_acc / dt
            print(f"step {step+1:5d}/{args.max_steps} | masked_ce {avg_l:.4f} | gnorm {grad_norm:.2f} | ~{tok_s/1e3:.1f}k tok/s | M_tok {tokens_seen/1e6:.1f}M")
            if wandb_run:
                wandb_run.log({"train/masked_ce": avg_l, "train/gnorm": grad_norm, "train/tokens_M": tokens_seen / 1e6}, step=step + 1)
            loss_acc, n_acc, tok_acc = 0.0, 0, 0
            t_log = time.time()

        if (step + 1) % args.eval_every == 0 or (step + 1) == args.max_steps:
            if is_main:
                eval_wrap = DiffusionWrapper(ema_net, tok.MASK, tok.PAD)
                val_ce = evaluate_val_diff(eval_wrap, val_ds, device, tok.EOS)
                zs_ce = evaluate_val_diff(eval_wrap, zs_ds, device, tok.EOS, n_batches=12)
                samples, svg_cards = [], []
                for cname, arch_i in [("istanbul_historic", 0), ("paris", 1), ("manhattan", 2), ("tokyo", 4)]:
                    cid = CITY_TO_ID[cname]
                    prompt = [tok.BOS, tok.tok2id[f"<CITY_{cid:02d}>"], tok.tok2id[f"<ARCH_{arch_i}>"], tok.COND_START, tok.COND_END, tok.GEN_START]
                    gen = generate_diffusion_remdm(ema_net, tok, prompt, device, gen_len=480, steps=48)
                    samples.append(gen)
                    svg_cards.append(tok.render_svg(gen, size_px=300, title=f"MDLM {cname} @ {step+1}"))
                urb = compute_urban_metrics(tok, samples); urb.pop("_areas", None)
                is_best = val_ce < best_val
                if is_best:
                    best_val = val_ce
                print(f"[EVAL-MDLM @{step+1}] val_ce={val_ce:.4f} | zs_ce={zs_ce:.4f} | poly_ok={urb['eval/valid_poly_pct']:.1f}% | align_err={urb['eval/road_align_err_deg']:.1f}deg")
                if wandb_run:
                    import wandb
                    wandb_run.log({"eval/val_ce": val_ce, "eval/zs_ce": zs_ce, **urb, "samples_svg": wandb.Html("<div>" + "".join(svg_cards) + "</div>")}, step=step + 1)
                if ((step + 1) % args.save_every == 0) or is_best or ((step + 1) == args.max_steps):
                    save_checkpoint(step + 1, epoch, cursor, best_val, tokens_seen, is_best=is_best)
                t_log = time.time()
            if is_ddp:
                dist.barrier()

        if (time.time() - t_boot) > args.time_budget_hours * 3600.0:
            if is_main:
                save_checkpoint(step + 1, epoch, cursor, best_val, tokens_seen, is_best=False)
                if upload_thread is not None:
                    upload_thread.join()
            if is_ddp:
                dist.barrier()
            break

    if is_main and upload_thread is not None and upload_thread.is_alive():
        upload_thread.join()
    if wandb_run:
        wandb_run.finish()
    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
