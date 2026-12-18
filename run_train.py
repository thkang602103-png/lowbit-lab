"""학습 실행 래퍼 — import를 완료한 뒤 train()을 호출하므로
파일 내 정의 순서 함정을 우회한다."""
import sys
sys.path.insert(0, ".")
from modeling.train import train

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", default="pilot")
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--n_layer", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--control_fp32", action="store_true")
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--no_bf16", action="store_true")
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--muon", action="store_true")
    ap.add_argument("--muon_lr", type=float, default=0.02)
    args = ap.parse_args()
    train(run_name=args.run_name, d=args.d, n_layer=args.n_layer,
          batch_size=args.batch_size, steps=args.steps, lr=args.lr, control_fp32=args.control_fp32, grad_accum=args.grad_accum, use_compile=args.compile,
          bf16_scratch=not args.no_bf16, use_ckpt=args.ckpt,
          use_muon=args.muon, muon_lr=args.muon_lr)
