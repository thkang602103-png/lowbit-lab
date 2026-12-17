"""end-to-end 처리량 벤치 — 커널 최적화의 진짜 성적표.
사용: python bench_suite.py [fp32|leto] [--compile] [--steps N]
실제 학습 조건(grad accum 포함)으로 스텝 시간을 재고, 메모리도 같이 본다.
"""
import sys, time, torch
sys.path.insert(0, ".")
from modeling.gpt import GPT
from quantlib import convert_to_quant
from quantlib.efpacked import PackedEFState
from quantlib.optim import QAdam

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "leto"
    use_compile = "--compile" in sys.argv
    nsteps = 30
    if "--steps" in sys.argv:
        nsteps = int(sys.argv[sys.argv.index("--steps") + 1])

    torch.manual_seed(0)
    dev = "cuda"
    d, L = 1280, 20
    micro_b = 8 if mode == "fp32" else 16
    accum = 4 if mode == "fp32" else 2

    model = GPT(32000, d, L, block_size=256)
    if mode == "leto":
        convert_to_quant(model, exclude_names=frozenset({"lm_head"}), weight_bits=None)
    model = model.to(dev)
    if use_compile:
        model = torch.compile(model)
    ef = PackedEFState(model) if mode == "leto" else None
    decay, nodecay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim >= 2 else nodecay).append(p)
    opt = QAdam([{"params": decay, "weight_decay": 0.1},
                 {"params": nodecay, "weight_decay": 0.0}],
                lr=6e-4, state_bits=None if mode == "fp32" else 8, stochastic=True)

    x = torch.randint(0, 32000, (micro_b, 256), device=dev)
    y = torch.randint(0, 32000, (micro_b, 256), device=dev)

    def step():
        opt.zero_grad()
        for _ in range(accum):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            (loss / accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ef is not None:
            ef.project()

    for _ in range(3): step()  # warmup+compile
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(nsteps): step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / nsteps
    toks = micro_b * 256 * accum
    print(f"BENCH {mode}{' compile' if use_compile else ''}: {toks/dt:.0f} tok/s | "
          f"step {dt*1000:.0f}ms | peakmem {torch.cuda.max_memory_allocated()/2**20:.0f}MiB")

if __name__ == "__main__":
    main()
