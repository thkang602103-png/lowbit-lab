"""데이터 파이프라인 데몬: FineWeb-10BT 샤드 다운로드 → BPE 토크나이저 → uint16 bin.

- 샤드 0의 텍스트로 BPE(vocab 32000)를 학습 (우리만의 토크나이저)
- 각 샤드를 토큰화해 data/fineweb.bin 에 uint16으로 append
- parquet는 토큰화 후 삭제 (디스크 절약)
- 진행상황은 data/build_log.txt — 크래시해도 샤드 단위로 재개 가능
"""
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TOK_PATH = DATA / "tokenizer.json"
BIN_PATH = DATA / "fineweb.bin"
META_PATH = DATA / "fineweb_meta.txt"
LOG = DATA / "build_log.txt"
VOCAB = 32000
N_SHARDS = 3  # ~20억 토큰 목표 (파일럿 150M x 20tok/param 커버)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def get_tokenizer(texts=None):
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    if TOK_PATH.exists():
        return Tokenizer.from_file(str(TOK_PATH))
    log("BPE 토크나이저 학습 시작 (vocab 32000)")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab=VOCAB, special_tokens=["<|endoftext|>"],
                                  show_progress=False)
    tok.train_from_iterator(texts, trainer)
    tok.save(str(TOK_PATH))
    log("토크나이저 저장 완료")
    return tok


def main():
    from huggingface_hub import hf_hub_download
    DATA.mkdir(exist_ok=True)
    done_shards = set()
    if META_PATH.exists():
        done_shards = set(META_PATH.read_text().split())

    for i in range(N_SHARDS):
        name = f"sample/10BT/{i:03d}_00000.parquet"
        if name in done_shards:
            log(f"샤드 {i}: 이미 완료 — 스킵")
            continue
        log(f"샤드 {i}: 다운로드 시작")
        t0 = time.time()
        path = hf_hub_download("HuggingFaceFW/fineweb", name, repo_type="dataset")
        log(f"샤드 {i}: 다운로드 완료 ({time.time()-t0:.0f}s)")

        table = pq.read_table(path, columns=["text"])
        texts = table.column("text").to_pylist()
        log(f"샤드 {i}: {len(texts)}개 문서")

        tok = get_tokenizer(texts=texts[:100000] if not TOK_PATH.exists() else None)

        t0 = time.time()
        total_tokens = 0
        with open(BIN_PATH, "ab") as fout:
            for j in range(0, len(texts), 2000):
                batch = texts[j:j + 2000]
                encs = tok.encode_batch(batch)
                for e in encs:
                    arr = np.array(e.ids, dtype=np.uint16)
                    arr.tofile(fout)
                    total_tokens += len(arr)
                if (j // 2000) % 50 == 0:
                    log(f"샤드 {i}: {j}/{len(texts)} 문서, 누적 {total_tokens/1e6:.0f}M 토큰")
        log(f"샤드 {i}: 토큰화 완료 — {total_tokens/1e6:.0f}M 토큰 ({time.time()-t0:.0f}s)")

        del texts, table
        Path(path).unlink()
        with open(META_PATH, "a") as f:
            f.write(name + "\n")
        log(f"샤드 {i}: parquet 삭제, 완료 기록")

    size_gb = BIN_PATH.stat().st_size / 1e9
    log(f"=== 전체 완료: {BIN_PATH.stat().st_size // 2 / 1e6:.0f}M 토큰 ({size_gb:.2f}GB) ===")


if __name__ == "__main__":
    main()
