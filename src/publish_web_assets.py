import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from huggingface_hub import HfApi
from cities import ARCHETYPES, CITIES, CITY_TO_ID
from tokenizer import GRID_SIZE, PolisTokenizer

tok = PolisTokenizer(num_cities=len(CITIES), num_archs=len(ARCHETYPES))
vocab = {
    "vocab_size": tok.vocab_size,
    "grid_size": GRID_SIZE,
    "x_offset": tok.x_offset,
    "y_offset": tok.y_offset,
    "BOS": tok.BOS, "EOS": tok.EOS, "PAD": tok.PAD,
    "COND_START": tok.COND_START, "COND_END": tok.COND_END, "GEN_START": tok.GEN_START,
    "CITY_UNK": tok.CITY_UNK, "ARCH_UNK": tok.ARCH_UNK,
    "END_R": tok.END_R, "END_B": tok.END_B,
    "tokens": tok.tokens,
    "road_start_ids": sorted(list(tok.road_start_ids)),
    "bldg_start_ids": sorted(list(tok.bldg_start_ids)),
    "cities": [{"name": c.name, "id": CITY_TO_ID[c.name], "arch": c.archetype, "holdout": c.holdout} for c in CITIES],
    "archetypes": {a: i for i, a in enumerate(ARCHETYPES)},
}
os.makedirs("/kaggle/working/web_pub", exist_ok=True)
vocab_p = "/kaggle/working/web_pub/tokenizer_vocab.json"
with open(vocab_p, "w") as f:
    json.dump(vocab, f)

def must_find(pat):
    hits = glob.glob(pat, recursive=True)
    assert hits, f"BULUNAMADI: {pat} -> Kaggle'da notebookdbc51b6f21 ciktisini Add Input ile ekleyin!"
    return hits[0]

api = HfApi(token=os.environ["HF_TOKEN"])
repo = f"{api.whoami()['name']}/polisweave-checkpoints"

targets = {
    "web/tokenizer_vocab.json": vocab_p,
    "web/polisweave_base_22m_int8.onnx": must_find("/kaggle/input/**/polisweave_base_22m_int8.onnx"),
    "web/polisweave_urban_dna.html": must_find("/kaggle/input/**/polisweave_urban_dna.html"),
    "web/polisweave_faz5_duel.html": must_find("/kaggle/input/**/polisweave_faz5_duel.html"),
    "web/faz5_report.json": must_find("/kaggle/input/**/faz5_report.json"),
}
for repo_path, local_path in targets.items():
    print(f"[UPLOAD] {local_path} -> {repo}/{repo_path}")
    api.upload_file(path_or_fileobj=local_path, path_in_repo=repo_path, repo_id=repo, repo_type="model")
print("[TAMAM] Tüm web varlıkları HF CDN'e yüklendi!")
