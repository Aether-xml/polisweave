import os
import numpy as np
import torch


class PackedUrbanDataset:
    """
    uint16 memmap dizilerini seq_len içine sıfır-sızıntılı olarak paketler.
    Her örneğin kendi RoPE pos_ids ve Prefix-LM maskesi korunur; deterministik devam (resume) destekler.
    """
    def __init__(self, data_dir: str, split: str, seq_len: int = 1536, pad_id: int = 0, seed: int = 42):
        self.tokens = np.memmap(f"{data_dir}/{split}_tokens.bin", dtype=np.uint16, mode="r")
        self.offsets = np.load(f"{data_dir}/{split}_offsets.npy")
        self.cond_lens = np.load(f"{data_dir}/{split}_cond_lens.npy")
        self.tasks = np.load(f"{data_dir}/{split}_tasks.npy")
        self.n_samples = len(self.cond_lens)
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.seed = seed

    def epoch_order(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed + epoch * 1009)
        return rng.permutation(self.n_samples)

    def pack_batch(self, order: np.ndarray, cursor: int, batch_size: int):
        S = self.seq_len
        B = batch_size
        ids_b = np.full((B, S), self.pad_id, dtype=np.int64)
        pos_b = np.zeros((B, S), dtype=np.int64)
        doc_b = np.full((B, S), -1, dtype=np.int32)
        cond_b = np.zeros((B, S), dtype=bool)

        cur = cursor
        for b in range(B):
            fill = 0
            doc_idx = 0
            while cur < len(order):
                si = int(order[cur])
                st, en = int(self.offsets[si]), int(self.offsets[si + 1])
                slen = en - st
                if slen > S:
                    cur += 1
                    continue
                if fill > 0 and fill + slen > S:
                    break
                clen = int(self.cond_lens[si])
                ids_b[b, fill : fill + slen] = self.tokens[st:en]
                pos_b[b, fill : fill + slen] = np.arange(slen, dtype=np.int64)
                doc_b[b, fill : fill + slen] = doc_idx
                cond_b[b, fill : fill + clen] = True
                fill += slen
                doc_idx += 1
                cur += 1
                if S - fill < 64:
                    break
        return (
            torch.from_numpy(ids_b),
            torch.from_numpy(pos_b),
            torch.from_numpy(doc_b),
            torch.from_numpy(cond_b),
            cur,
        )


def build_prefix_packed_mask(doc_ids: torch.Tensor, is_cond: torch.Tensor) -> torch.Tensor:
    """
    SDPA uyumlu boolean maske (True=dikkat et, False=maskele).
    <PAD> satırlarında tümü False kaynaklı NaN oluşmaması için i==j köşegeni her zaman açık bırakılır.
    """
    B, S = doc_ids.shape
    device = doc_ids.device
    idx = torch.arange(S, device=device)
    causal = idx.unsqueeze(0) <= idx.unsqueeze(1)  # (S, S)
    same_doc = (doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & (doc_ids.unsqueeze(2) >= 0)
    both_cond = is_cond.unsqueeze(2) & is_cond.unsqueeze(1)
    pad_diag = (doc_ids.unsqueeze(2) < 0) & torch.eye(S, device=device, dtype=torch.bool).unsqueeze(0)
    allow = (same_doc & (causal.unsqueeze(0) | both_cond)) | pad_diag
    return allow.unsqueeze(1)  # (B, 1, S, S)
