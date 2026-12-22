import argparse
from pathlib import Path

import torch

from model import ModelConfig, TinyGPT
from train import autocast


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyGPT(ModelConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["chars"]


def main():
    parser = argparse.ArgumentParser(description="Generate text from a tinyGPT LatentMoE or standard MoE checkpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--tokens", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.dtype == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("--dtype bf16 requires a CUDA GPU with BF16 support")
    model, chars = load_model(args.checkpoint)
    model.to(device).eval()
    stoi = {ch: i for i, ch in enumerate(chars)}
    if not args.prompt or any(ch not in stoi for ch in args.prompt):
        parser.error("prompt must be nonempty and use characters from the training vocabulary")
    torch.manual_seed(args.seed)
    idx = torch.tensor([[stoi[ch] for ch in args.prompt]], dtype=torch.long, device=device)
    with autocast(device, args.dtype):
        tokens = model.generate(idx, args.tokens, args.temperature)
    print("".join(chars[i] for i in tokens[0].tolist()))


if __name__ == "__main__":
    main()
