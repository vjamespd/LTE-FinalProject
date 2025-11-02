import argparse, os, sys, re, html, math
from pathlib import Path
from typing import List
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ----------------- args -----------------
ap = argparse.ArgumentParser()
ap.add_argument("--infile", default="data/mono/en.txt")
ap.add_argument("--outfile", default="data/en2ilo_bt.tsv")  # ILO \t EN
ap.add_argument("--max_lines", type=int, default=50000)
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--max_new_tokens", type=int, default=128)
ap.add_argument("--num_beams", type=int, default=4)
ap.add_argument("--skip_if_exists", action="store_true",
               help="Skip lines that are already in outfile (resume).")
args = ap.parse_args()

os.makedirs(os.path.dirname(args.outfile), exist_ok=True)

# ----------------- basic cleaning -----------------
SPLIT_MULTI = re.compile(r"\s+")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
def clean_en(s: str) -> str:
    s = html.unescape(s)
    s = s.replace("\u200b", "")
    s = URL_RE.sub("", s)
    s = SPLIT_MULTI.sub(" ", s).strip()
    return s

def keep(s: str) -> bool:
    if len(s) < 30 or len(s) > 250: return False
    toks = s.split()
    if not (6 <= len(toks) <= 45): return False
    digits = sum(ch.isdigit() for ch in s)
    if digits / max(1, len(s)) > 0.25: return False
    return True

# ----------------- load model -----------------
MODEL = "facebook/nllb-200-distilled-600M"  # supports ilo_Latn
SRC = "eng_Latn"
TGT = "ilo_Latn"

print("🔄 Loading tokenizer/model…")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# set languages
tokenizer.src_lang = SRC
forced_bos_id = tokenizer.convert_tokens_to_ids(TGT)

# ----------------- resume support -----------------
done_en = set()
if args.skip_if_exists and Path(args.outfile).exists():
    with open(args.outfile, "r", encoding="utf-8") as f:
        for line in f:
            try:
                ilo, en = line.rstrip("\n").split("\t", 1)
                done_en.add(en)
            except ValueError:
                continue
    print(f"↩️  Resume: found {len(done_en)} already translated lines")

# ----------------- read & filter input -----------------
uniq = []
seen = set()
with open(args.infile, "r", encoding="utf-8") as f:
    for line in f:
        en = clean_en(line)
        if not en or not keep(en): continue
        if en in seen: continue
        if args.skip_if_exists and en in done_en: continue
        seen.add(en)
        uniq.append(en)
        if len(uniq) >= args.max_lines: break

print(f"📦 Will translate {len(uniq)} EN lines → ILO")

# ----------------- batching helper -----------------
def chunks(lst: List[str], n: int):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

# ----------------- generate -----------------
w = open(args.outfile, "a", encoding="utf-8")
total = 0
for batch in chunks(uniq, args.batch_size):
    inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_id,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams
        )
    outs = tokenizer.batch_decode(generated, skip_special_tokens=True)
    for ilo, en in zip(outs, batch):
        ilo = ilo.strip()
        if not ilo: continue
        w.write(f"{ilo}\t{en}\n")
        total += 1
    if total % 200 == 0:
        print(f"… {total} lines written")

w.close()
print(f"✅ Done. Wrote {total} synthetic pairs to {args.outfile}")
