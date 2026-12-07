import argparse
import copy
import json
import math
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.distributed as dist
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from torch.nn.parallel import DistributedDataParallel as DDP

from cities import ARCHETYPES, CITY_TO_ID
from dataset import PackedUrbanDataset, build_prefix_packed_mask
from eval_urban import compute_urban_metrics, generate_with_grammar
from model import PolisConfig, PolisWeaveModel
from muon import Muon
from tokenizer import PolisTokenizer


def setup_ddp():
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        return True, rank, local_rank, world
    return False, 0, 0, 1


def get_lr_mult(step: int, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if step >= max_steps:
        return 0.1
    prog = (step - warmup) / max(1, max_steps - warmup)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate_val(model, ds: PackedUrbanDataset, device: torch.device, n_batches: int = 24, batch_size: int = 8):
    model.eval()
    order = ds.epoch_order(0)
    cur = 0
    losses = []
    for _ in range(n_batches):
        if cur >= len(order):
            break
        ids, pos, doc, is_c, cur = ds.pack_batch(order, cur, batch_size)
        ids, pos, doc, is_c = ids.to(device), pos.to(device), doc.to(device), is_c.to(device)
        mask = build_prefix_packed_mask(doc, is_c)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _, loss0 = model(ids, pos, mask, doc, is_c)
        losses.append(float(loss0.item()))
    model.train()
    return float(np.mean(losses)) if losses else 99.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", type=str, default="polisweave-base-22m")
    p.add_argument("--data_dir", type=str, default="/tmp/polisweave_memmap")
    p.add_argument("--ckpt_dir", type=str, default="/kaggle/working/checkpoints")
    p.add_argument("--hf_data_repo", type=str, default="")
    p.add_argument("--hf_ckpt_repo", type=str, default="")
    p.add_argument("--resume_hf", action="store_true")
    p.add_argument("--max_steps", type=int, default=20000)
    p.add_argument("--warmup_steps", type=int, default=400)
    p.add_argument("--seq_len", type=int, default=1536)
    p.add_argument("--micro_batch", type=int, default=6)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--muon_lr", type=float, default=0.015)
    p.add_argument("--adam_lr", type=float, default=1.5e-3)
    p.add_argument("--n_layers", type=int, default=16)
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--n_loops", type=int, default=1)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--overfit_batches", type=int, default=0, help=">0 ise sanity/overfit testi")
    p.add_argument("--time_budget_hours", type=float, default=11.15)
    args = p.parse_args()

    is_ddp, rank, local_rank, world = setup_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = (rank == 0)
    t_boot = time.time()

    hf_token = os.environ.get("HF_TOKEN", "")
    api = HfApi(token=hf_token) if (is_main and hf_token) else None
    hf_user = api.whoami()["name"] if api else ""
    hf_data_repo = args.hf_data_repo or (f"{hf_user}/polisweave-data" if hf_user else "")
    hf_ckpt_repo = args.hf_ckpt_repo or (f"{hf_user}/polisweave-checkpoints" if hf_user else "")

    if is_main:
        os.makedirs(args.data_dir, exist_ok=True)
        os.makedirs(args.ckpt_dir, exist_ok=True)
        if hf_data_repo and not os.path.exists(f"{args.data_dir}/train_tokens.bin"):
            print(f"[HF] Veri seti indiriliyor: {hf_data_repo} -> {args.data_dir}")
            snapshot_download(
                repo_id=hf_data_repo, repo_type="dataset",
                local_dir=args.data_dir, token=hf_token,
                allow_patterns=["*.bin", "*.npy", "meta.json"],
            )
        if api and hf_ckpt_repo:
            try:
                api.repo_info(repo_id=hf_ckpt_repo, repo_type="model")
            except Exception:
                api.create_repo(repo_id=hf_ckpt_repo, repo_type="model", private=True, exist_ok=True)

    if is_ddp:
        dist.barrier()

    with open(f"{args.data_dir}/meta.json") as f:
        meta = json.load(f)

    tok = PolisTokenizer(num_cities=len(CITY_TO_ID), num_archs=len(ARCHETYPES))
    cfg = PolisConfig(
        vocab_size=meta["vocab_size"],
        max_seq_len=args.seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_loops=args.n_loops,
    )

    torch.manual_seed(42 + rank)
    raw_model = PolisWeaveModel(cfg).to(device)
    ema_model = copy.deepcopy(raw_model).eval() if is_main else None

    if is_main:
        n_tot = sum(p.numel() for p in raw_model.parameters())
        n_inf = sum(p.numel() for n, p in raw_model.named_parameters() if "mtp_heads" not in n)
        print(f"[MODEL] {args.run_name}: {n_tot/1e6:.2f}M eğitim | {n_inf/1e6:.2f}M çıkarım param | world={world}")

    # Parametreleri 2D Muon ve diğerleri (AdamW) olarak ayır
    muon_params, adam_params = [], []
    seen = set()
    for name, param in raw_model.named_parameters():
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
            dl_path = hf_hub_download(
                repo_id=hf_ckpt_repo, repo_type="model",
                filename=f"{args.run_name}/latest.pt", token=hf_token,
                local_dir=args.ckpt_dir,
            )
            os.replace(dl_path, ckpt_local)
            print(f"[RESUME] HF üzerinden checkpoint indirildi: {ckpt_local}")
        except Exception as e:
            print(f"[RESUME] HF'de mevcut checkpoint yok, sıfırdan başlanıyor ({e})")

    if is_ddp:
        dist.barrier()

    if os.path.exists(ckpt_local):
        ckpt = torch.load(ckpt_local, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if is_main and "ema" in ckpt:
            ema_model.load_state_dict(ckpt["ema"])
        opt_muon.load_state_dict(ckpt["opt_muon"])
        opt_adam.load_state_dict(ckpt["opt_adam"])
        scaler.load_state_dict(ckpt["scaler"])
        start_step = int(ckpt["step"])
        epoch = int(ckpt["epoch"])
        cursor = int(ckpt["cursor"])
        best_val = float(ckpt["best_val"])
        tokens_seen = int(ckpt.get("tokens_seen", 0))
        if is_main:
            print(f"[RESUME] Adım {start_step} | epoch={epoch} cursor={cursor} | best_val={best_val:.4f}")

    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if is_ddp else raw_model

    train_ds = PackedUrbanDataset(args.data_dir, "train", seq_len=args.seq_len, pad_id=tok.PAD, seed=42)
    val_ds = PackedUrbanDataset(args.data_dir, "val", seq_len=args.seq_len, pad_id=tok.PAD, seed=99)
    zs_ds = PackedUrbanDataset(args.data_dir, "zeroshot", seq_len=args.seq_len, pad_id=tok.PAD, seed=77)

    wandb_run = None
    if is_main and os.environ.get("WANDB_API_KEY"):
        import wandb
        wandb_run = wandb.init(
            project="polisweave", name=args.run_name, id=args.run_name, resume="allow",
            config=vars(args),
        )

    upload_thread = None

    def save_checkpoint(step_now: int, ep_now: int, cur_now: int, b_val: float, t_seen: int, is_best: bool = False):
        nonlocal upload_thread
        if not is_main:
            return
        if upload_thread is not None and upload_thread.is_alive():
            upload_thread.join()
        tmp_p = f"{args.ckpt_dir}/{args.run_name}_tmp.pt"
        payload = {
            "model": raw_model.state_dict(),
            "ema": ema_model.state_dict(),
            "opt_muon": opt_muon.state_dict(),
            "opt_adam": opt_adam.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step_now,
            "epoch": ep_now,
            "cursor": cur_now,
            "best_val": b_val,
            "tokens_seen": t_seen,
            "cfg": vars(cfg),
        }
        torch.save(payload, tmp_p)
        os.replace(tmp_p, ckpt_local)
        if is_best:
            torch.save(ema_model.state_dict(), f"{args.ckpt_dir}/{args.run_name}_best_ema.pt")

        if api and hf_ckpt_repo:
            def _bg_upload():
                try:
                    api.upload_file(
                        path_or_fileobj=ckpt_local,
                        path_in_repo=f"{args.run_name}/latest.pt",
                        repo_id=hf_ckpt_repo, repo_type="model",
                    )
                    if is_best:
                        api.upload_file(
                            path_or_fileobj=f"{args.ckpt_dir}/{args.run_name}_best_ema.pt",
                            path_in_repo=f"{args.run_name}/best_ema.pt",
                            repo_id=hf_ckpt_repo, repo_type="model",
                        )
                except Exception as exc:
                    print(f"[HF WARN] Arka plan yedekleme hatası: {exc}")
            upload_thread = threading.Thread(target=_bg_upload, daemon=True)
            upload_thread.start()

    order = train_ds.epoch_order(epoch)
    fixed_overfit_batches = []
    if args.overfit_batches > 0:
        c_tmp = 0
        for _ in range(args.overfit_batches):
            b_pack = train_ds.pack_batch(order, c_tmp, args.micro_batch)
            c_tmp = b_pack[4]
            fixed_overfit_batches.append(b_pack[:4])

    model.train()
    t_log = time.time()
    loss_acc, n_acc = 0.0, 0
    skipped_spikes = 0

    for step in range(start_step, args.max_steps):
        mult = get_lr_mult(step, args.warmup_steps, args.max_steps)
        for g in opt_muon.param_groups:
            g["lr"] = args.muon_lr * mult
        for g in opt_adam.param_groups:
            g["lr"] = args.adam_lr * mult

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        step_loss0 = 0.0

        for micro in range(args.grad_accum):
            if args.overfit_batches > 0:
                ids, pos, doc, is_c = fixed_overfit_batches[(step * args.grad_accum + micro) % len(fixed_overfit_batches)]
            else:
                # Her rank aynı global cursor üzerinde kendi micro-dilimini alır
                if cursor + args.micro_batch * world * 3 >= len(order):
                    epoch += 1
                    order = train_ds.epoch_order(epoch)
                    cursor = 0
                # Sıralı rank ayrımı
                local_cur = cursor
                for r_i in range(world):
                    b_res = train_ds.pack_batch(order, local_cur, args.micro_batch)
                    local_cur = b_res[4]
                    if r_i == rank:
                        ids, pos, doc, is_c = b_res[:4]
                cursor = local_cur

            ids, pos, doc, is_c = ids.to(device, non_blocking=True), pos.to(device, non_blocking=True), doc.to(device, non_blocking=True), is_c.to(device, non_blocking=True)
            mask = build_prefix_packed_mask(doc, is_c)
            tokens_seen += int((doc >= 0).sum().item()) * world

            sync_ctx = model.no_sync() if (is_ddp and micro < args.grad_accum - 1) else torch.enable_grad()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    loss, loss0 = model(ids, pos, mask, doc, is_c)
                    loss_scaled = loss / args.grad_accum
                scaler.scale(loss_scaled).backward()
                step_loss0 += float(loss0.item()) / args.grad_accum

        scaler.unscale_(opt_muon)
        scaler.unscale_(opt_adam)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())

        # Gradient Spike & NaN Koruması (scaler.update() mutlaka çağrılmalı!)
        if (not math.isfinite(step_loss0)) or (not math.isfinite(grad_norm)) or (step > 80 and grad_norm > 20.0):
            skipped_spikes += 1
            scaler.update()
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            if is_main:
                print(f"[SPIKE-GUARD] step={step} atlandı (loss={step_loss0:.3f}, gnorm={grad_norm:.2f})")
            continue

        scaler.step(opt_muon)
        scaler.step(opt_adam)
        scaler.update()

        if is_main:
            with torch.no_grad():
                for p_ema, p_raw in zip(ema_model.parameters(), raw_model.parameters()):
                    p_ema.data.lerp_(p_raw.data, 0.001)

        loss_acc += step_loss0
        n_acc += 1

        if is_main and (step + 1) % 25 == 0:
            dt = max(1e-3, time.time() - t_log)
            avg_l = loss_acc / max(1, n_acc)
            tok_s = (25 * args.grad_accum * args.micro_batch * args.seq_len * world) / dt
            print(f"step {step+1:5d}/{args.max_steps} | loss {avg_l:.4f} | gnorm {grad_norm:.2f} | ~{tok_s/1e3:.1f}k tok/s | M_tok {tokens_seen/1e6:.1f}M")
            if wandb_run:
                wandb_run.log({"train/loss": avg_l, "train/gnorm": grad_norm, "train/lr_muon": args.muon_lr * mult, "train/tokens_M": tokens_seen / 1e6}, step=step + 1)
            loss_acc, n_acc = 0.0, 0
            t_log = time.time()

        # Periyodik Değerlendirme & Görsel SVG Üretimi
        if (step + 1) % args.eval_every == 0 or (step + 1) == args.max_steps:
            if is_main:
                val_l = evaluate_val(ema_model, val_ds, device)
                zs_l = evaluate_val(ema_model, zs_ds, device, n_batches=16)
                # 4 farklı ikonik şehirden SVG örnek üret ve geometri metriklerini ölç
                samples = []
                svg_cards = []
                for cname, arch_i in [("istanbul_historic", 0), ("paris", 1), ("manhattan", 2), ("tokyo", 4)]:
                    cid = CITY_TO_ID[cname]
                    prompt = [tok.BOS, tok.tok2id[f"<CITY_{cid:02d}>"], tok.tok2id[f"<ARCH_{arch_i}>"], tok.COND_START, tok.COND_END, tok.GEN_START]
                    gen = generate_with_grammar(ema_model, tok, prompt, device, max_new_tokens=600)
                    samples.append(gen)
                    svg_cards.append(tok.render_svg(gen, size_px=300, title=f"{cname} @ {step+1}"))
                urb_metrics = compute_urban_metrics(tok, samples)
                is_best = val_l < best_val
                if is_best:
                    best_val = val_l
                print(f"[EVAL @{step+1}] val={val_l:.4f} | zs={zs_l:.4f} | poly_ok={urb_metrics['eval/valid_poly_pct']:.1f}% | align_err={urb_metrics['eval/road_align_err_deg']:.1f}°")
                if wandb_run:
                    import wandb
                    html_grid = "<div style='display:flex;gap:8px;flex-wrap:wrap'>" + "".join(svg_cards) + "</div>"
                    wandb_run.log({"eval/val_loss": val_l, "eval/zeroshot_loss": zs_l, **urb_metrics, "samples_svg": wandb.Html(html_grid)}, step=step + 1)
                save_checkpoint(step + 1, epoch, cursor, best_val, tokens_seen, is_best=is_best)
            if is_ddp:
                dist.barrier()
        elif (step + 1) % args.save_every == 0:
            if is_main:
                save_checkpoint(step + 1, epoch, cursor, best_val, tokens_seen, is_best=False)
            if is_ddp:
                dist.barrier()

        # 11.15. saat dolduğunda Hesap B'ye temiz devir için güvenli çıkış
        if (time.time() - t_boot) > args.time_budget_hours * 3600.0:
            if is_main:
                print(f"[TIME-BUDGET] {args.time_budget_hours}h sınırına ulaşıldı. Son checkpoint HF'ye yükleniyor...")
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
