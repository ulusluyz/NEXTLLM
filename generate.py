import argparse
import json
from pathlib import Path

from config import ModelConfig, get_tiny_config, get_100m_config, get_300m_config, get_500m_config, get_1b_config
from model import NEXTModel
from tokenizer import Tokenizer
from checkpoint import read_checkpoint
from inference import generate_tokens, generate_batch
from utils import get_device


def main():
    parser = argparse.ArgumentParser(description="NEXTLLM - Token Generation CLI")
    parser.add_argument("--prompt", default="NEXTLLM")
    parser.add_argument("--preset", choices=["tiny", "100m", "300m", "500m", "1b"], default=None,
                        help="Architecture for untrained runs; checkpoint config takes precedence")
    parser.add_argument("--checkpoint")
    parser.add_argument("--tokenizer_file")
    parser.add_argument("--max_new_tokens", type=int, default=30)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--no_cache", action="store_true")
    parser.add_argument("--num_beams", type=int, default=1,
                        help="Above 1: deterministic beam search, without sampling filters")
    parser.add_argument("--length_penalty", type=float, default=1.0)
    parser.add_argument("--prompts_file", help="JSON array of prompt strings for batched generation")
    args = parser.parse_args()
    device = get_device()
    checkpoint = read_checkpoint(args.checkpoint) if args.checkpoint else None
    v2 = checkpoint is not None and checkpoint.get('extra_info', {}).get('runtime') == 'nextllm-v2'
    tokenizer_class = Tokenizer
    if v2:
        from nextllm_v2.tokenization import TurkishTokenizer
        tokenizer_class = TurkishTokenizer
    supplied = tokenizer_class.load(args.tokenizer_file) if args.tokenizer_file else None
    if checkpoint is not None:
        if checkpoint.get("config") is None or (not v2 and checkpoint.get("tokenizer") is None):
            raise ValueError("Legacy checkpoint lacks config/tokenizer; create a new training bundle")
        config = ModelConfig(**checkpoint["config"])
        if v2:
            from nextllm_v2.bundles import validate
            checkpoint, tokenizer = validate(checkpoint)
        else:
            tokenizer = Tokenizer.from_dict(checkpoint["tokenizer"])
        if supplied is not None and supplied.fingerprint != tokenizer.fingerprint:
            raise ValueError("Supplied tokenizer does not match checkpoint")
    else:
        tokenizer = supplied or Tokenizer()
        presets = {"tiny": get_tiny_config, "100m": get_100m_config, "300m": get_300m_config,
                   "500m": get_500m_config, "1b": get_1b_config}
        config = presets[args.preset or "tiny"]()
        config.vocab_size = tokenizer.vocab_size
    model = NEXTModel(config).to(device)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        print("Running on randomly initialized (untrained) NEXTLLM core.")
    # BOS makes an empty prompt a valid request and matches the training format.
    prompt_ids = [tokenizer.bos_id] + tokenizer.encode(args.prompt)
    options = dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                   top_k=args.top_k, top_p=args.top_p, eos_id=tokenizer.eos_id,
                   device=device, use_cache=not args.no_cache,
                   num_beams=args.num_beams, length_penalty=args.length_penalty)
    if args.prompts_file:
        prompts = json.loads(Path(args.prompts_file).read_text(encoding="utf-8"))
        if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
            parser.error("prompts_file must contain a nonempty JSON array of strings")
        encoded = [[tokenizer.bos_id] + tokenizer.encode(p) for p in prompts]
        outputs = generate_batch(model, encoded, pad_id=tokenizer.pad_id, **options)
        print(json.dumps([{"prompt":p,"continuation":tokenizer.decode(ids[len(prefix):])}
                          for p, prefix, ids in zip(prompts, encoded, outputs)],ensure_ascii=False))
        return
    output_ids = generate_tokens(model, prompt_ids, **options)
    print("\n--- Generation Result ---")
    print(f"Prompt: {args.prompt!r}")
    print(f"Generated Output: {tokenizer.decode(output_ids[1:])!r}")


if __name__ == "__main__":
    main()
