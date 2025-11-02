import os, re
from datasets import load_dataset

os.makedirs("data/mono", exist_ok=True)

sources = [
    ("openwebtext", None),
    ("bookcorpusopen", None),
    ("wikitext", "wikitext-103-v1"),
]

SPLIT = re.compile(r'(?<=[.!?])\s+')
TARGET = 50_000
sentences = []

def stream(name, cfg=None):
    # key change: trust_remote_code=True
    if cfg:
        return load_dataset(name, cfg, split="train", streaming=True, trust_remote_code=True)
    return load_dataset(name, split="train", streaming=True, trust_remote_code=True)

for name, cfg in sources:
    print(f"🔄 Loading {name}...")
    try:
        ds = stream(name, cfg)
    except Exception as e:
        print(f"⚠️ Skipping {name} due to: {e}")
        continue

    for ex in ds:
        text = (ex.get("text") or "").strip()
        if not text:
            continue
        for s in SPLIT.split(text):
            s = s.strip()
            if 30 <= len(s) <= 250:
                sentences.append(s)
                if len(sentences) % 5000 == 0:
                    print(f"… collected {len(sentences)}")
                if len(sentences) >= TARGET:
                    with open("data/mono/en.txt", "w", encoding="utf-8") as f:
                        f.write("\n".join(sentences))
                    print(f"✅ Final: {len(sentences)} English sentences saved to data/mono/en.txt")
                    raise SystemExit

print(f"ℹ️ Stream ended with {len(sentences)} sentences. Writing them anyway…")
with open("data/mono/en.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(sentences))
print(f"✅ Final: {len(sentences)} English sentences saved to data/mono/en.txt")
