"""체크포인트에서 텍스트 생성 (base 모델 형식: <|시작|> 프롬프트 → ... <|종료|>).

예)
  python scripts/generate.py --ckpt checkpoints/base/best.pt --prompt "신경 가소성이란" \\
      --max_new_tokens 200 --temperature 0.8 --top_k 50 --top_p 0.95
  --session 을 주면 MemorySession 으로 생성 (윈도를 넘는 내용은 기억에 기록, 추론 중 학습)
  --memorize_file 로 텍스트 파일을 먼저 기억에 기록할 수 있다.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from esiak.config import Config  # noqa: E402
from esiak.inference import MemorySession  # noqa: E402
from esiak.model import Transformer  # noqa: E402
from esiak.sampling import generate_text  # noqa: E402
from esiak.tokenizer import Tokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/base/best.pt")
    ap.add_argument("--tokenizer", default=None, help="기본: 체크포인트 설정의 tokenizer_path")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--num_samples", type=int, default=1)
    ap.add_argument("--session", action="store_true", help="MemorySession 사용 (추론 중 기억 학습)")
    ap.add_argument("--memorize_file", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = Config.from_dict(ckpt["config"])
    model = Transformer(cfg.model).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = Tokenizer(args.tokenizer or cfg.train.tokenizer_path)

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    ctx = torch.autocast(device_type=device, dtype=dtype) if dtype != torch.float32 else torch.autocast(device, enabled=False)
    for i in range(args.num_samples):
        session = None
        if args.session or args.memorize_file:
            session = MemorySession(model)  # 샘플마다 새 세션 = 기본값 기억
            if args.memorize_file:
                with open(args.memorize_file, encoding="utf-8") as f:
                    ids = tok.encode_document(f.read())
                session.memorize(torch.tensor([ids], device=device))
        with ctx:
            out = generate_text(model, tok, args.prompt, args.max_new_tokens, args.temperature,
                                args.top_k if args.top_k > 0 else None,
                                args.top_p if args.top_p < 1 else None, session=session)
        print(f"===== sample {i} =====\n{args.prompt}{out}\n")


if __name__ == "__main__":
    main()
