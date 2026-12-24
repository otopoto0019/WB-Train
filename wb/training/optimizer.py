import os

import torch


def create_optimizer(model, args, parser):
    model.to(args.device)
    optim_options = {}
    if args.device == "cuda":
        precision = os.getenv("WB_PRECISION", "fp32")
        if precision not in ("fp32", "tf32", "bf16"):
            parser.error("WB_PRECISION must be fp32, tf32 or bf16")
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            parser.error("BF16 unavailable on this GPU")
        torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
        if os.getenv("WB_FUSED_ADAM") == "1":
            optim_options["fused"] = True
    return torch.optim.Adam(model.parameters(), lr=args.lr, **optim_options)
