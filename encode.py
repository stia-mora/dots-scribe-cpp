"""Create prompt embeddings with the official processor, time markers and BF16 encoder."""

import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from dots_scribe.hf_runtime import DotsScribeHF
from dots_scribe.prompts import load_prompts
from safetensors.torch import load_file
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
)


class Prompt:
    _torch = torch
    time_marker_interval_s = 2.0
    time_marker_format = "seconds"
    system_prompt, user_prompt = load_prompts()
    build = DotsScribeHF._build_inputs


@torch.inference_mode()
def encode(wav, out):
    torch.set_num_threads(6)
    p = Prompt()
    p.processor = AutoProcessor.from_pretrained("source", local_files_only=True)
    d, duration = p.build(wav)
    cfg = AutoConfig.from_pretrained("source", local_files_only=True).thinker_config
    ids = d["input_ids"][0]
    mask = ids == cfg.audio_token_id
    print(
        f"{duration:.2f}s, {len(ids)} prompt tokens, {int(mask.sum())} audio tokens.",
        flush=True,
    )
    if not mask.any():
        raise ValueError("No audio features.")
    if out == "--test":
        return
    cfg.audio_config._attn_implementation = "sdpa"
    weights = load_file("models/encoder.safetensors")
    tok = weights.pop("thinker.model.embed_tokens.weight")
    embeds = tok[ids].clone()
    torch.set_default_dtype(torch.bfloat16)
    try:
        tower = Qwen3OmniMoeAudioEncoder(cfg.audio_config)
    finally:
        torch.set_default_dtype(torch.float32)
    tower.load_state_dict(weights, strict=True, assign=True)
    tower = tower.eval().to("cuda", dtype=torch.bfloat16)
    feat = d["input_features"].to("cuda", dtype=torch.bfloat16)
    fm = d["feature_attention_mask"].to("cuda")
    feat = feat.permute(0, 2, 1)[fm.bool()].permute(1, 0)
    audio = tower(feat, feature_lens=fm.sum(dim=1), return_dict=True).last_hidden_state
    assert audio.shape == embeds[mask].shape and torch.isfinite(audio).all()
    embeds[mask] = audio.cpu()
    embeds.float().contiguous().numpy().tofile(out)
    print(
        "Encoder peak %.0f MiB" % (torch.cuda.max_memory_allocated() / 2**20),
        flush=True,
    )


if __name__ == "__main__":
    encode(*sys.argv[1:])
