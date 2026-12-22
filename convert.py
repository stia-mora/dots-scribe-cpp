"""Build dots.scribe audio + a Qwen3MoE text-only GGUF from the pinned BF16 release."""

import concurrent.futures as cf
import ctypes as C
import hashlib
import json
import math
import struct
import time
from pathlib import Path

import gguf
import numpy as np
from gguf import GGMLQuantizationType as Q

src = Path("source")
dest = Path("converted")
dest.mkdir(exist_ok=True)
manifest = {
    x["Path"]: x for x in json.load(open("manifest.json", encoding="utf-8-sig"))
}
index_name = "model.safetensors.index.json"
index_bytes = (src / index_name).read_bytes()
if hashlib.sha256(index_bytes).hexdigest() != manifest[index_name]["Sha256"]:
    raise ValueError("Index does not match the pinned revision")
idx = json.loads(index_bytes)["weight_map"]
lib = C.CDLL(str(Path("bin/ggml-base.dll").resolve()))
quant = lib.ggml_quantize_chunk
quant.argtypes = [
    C.c_int,
    C.c_void_p,
    C.c_void_p,
    C.c_int64,
    C.c_int64,
    C.c_int64,
    C.c_void_p,
]
quant.restype = C.c_size_t


def metadata(out):
    w = gguf.GGUFWriter(out, "qwen3moe")
    w.add_name("dots.scribe Thinker audio-only Q4_K + Q5_K down")
    w.add_quantization_version(2)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_K_M)
    w.add_context_length(65536)
    w.add_embedding_length(2048)
    w.add_block_count(48)
    w.add_feed_forward_length(768)
    w.add_expert_feed_forward_length(768)
    w.add_expert_count(128)
    w.add_expert_used_count(8)
    w.add_expert_weights_norm(True)
    w.add_head_count(32)
    w.add_head_count_kv(4)
    w.add_key_length(128)
    w.add_value_length(128)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1e6)
    w.add_rope_dimension_count(128)
    t = json.loads((src / "tokenizer.json").read_bytes())
    toks = [f"[PAD{i}]" for i in range(152064)]
    types = [5] * len(toks)
    for s, i in t["model"]["vocab"].items():
        toks[i] = s
        types[i] = 1
    for x in t["added_tokens"]:
        i = x["id"]
        toks[i] = x["content"]
        types[i] = 3 if x["special"] else 4
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(toks)
    w.add_token_types(types)
    w.add_token_merges(
        [x if isinstance(x, str) else " ".join(x) for x in t["model"]["merges"]]
    )
    w.add_bos_token_id(151643)
    w.add_eos_token_id(151645)
    w.add_pad_token_id(151643)
    w.add_add_bos_token(False)
    return w


def layout():
    yield "token_embd", "model.embed_tokens", (152064, 2048), Q.Q8_0
    yield "output", "lm_head", (152064, 2048), Q.Q8_0
    yield "output_norm", "model.norm", (2048,), Q.F32
    for i in range(48):
        b = f"blk.{i}."
        p = f"model.layers.{i}."
        yield b + "attn_norm", p + "input_layernorm", (2048,), Q.F32
        yield b + "ffn_norm", p + "post_attention_layernorm", (2048,), Q.F32
        yield b + "ffn_gate_inp", p + "mlp.gate", (128, 2048), Q.F32
        for a in ("q", "k"):
            yield (
                b + "attn_" + a + "_norm",
                p + "self_attn." + a + "_norm",
                (128,),
                Q.F32,
            )
        for a, dim in [
            ("q", (4096, 2048)),
            ("k", (512, 2048)),
            ("v", (512, 2048)),
            ("o", (2048, 4096)),
        ]:
            yield (
                b + "attn_" + ("output" if a == "o" else a),
                p + "self_attn." + a + "_proj",
                dim,
                Q.Q8_0,
            )
        for a in ("gate", "up", "down"):
            down = a == "down"
            yield (
                b + "ffn_" + a + "_exps",
                p + "mlp.experts.{}." + a + "_proj",
                ((128, 2048, 768) if down else (128, 768, 2048)),
                (Q.Q5_K if down else Q.Q4_K),
            )


def nbytes(shape, q):
    n, s = gguf.GGML_QUANT_SIZES[q]
    assert shape[-1] % n == 0
    return math.prod(shape) // n * s


def pack(arr, q):
    data = (arr.astype(np.uint32) << 16).view(np.float32)
    if q == Q.F32:
        return data
    buf = np.empty(nbytes(arr.shape, q), dtype=np.uint8)
    count = quant(
        q, data.ctypes.data, buf.ctypes.data, 0, arr.shape[0], arr.shape[1], None
    )
    assert count == buf.nbytes
    return buf


def audio(file):
    # Preserve the byte representation, including exact BF16 prompt embeddings.
    with file.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        new = {}
        off = 0
        ranges = []
        for k, x in header.items():
            if (
                k.startswith("thinker.audio_tower.")
                or k == "thinker.model.embed_tokens.weight"
            ):
                start, end = x["data_offsets"]
                ranges.append((start, end - start))
                x["data_offsets"] = [off, off + end - start]
                new[k.removeprefix("thinker.audio_tower.")] = x
                off += end - start
        assert off > 1e9 and "thinker.model.embed_tokens.weight" in new
        raw = json.dumps(new, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with (dest / "encoder.tmp").open("wb") as g:
            g.write(struct.pack("<Q", len(raw)) + raw)
            for start, count in ranges:
                f.seek(8 + size + start)
                while count:
                    buf = f.read(min(count, 8 << 20))
                    assert buf
                    g.write(buf)
                    count -= len(buf)
    (dest / "encoder.tmp").replace(dest / "encoder.safetensors")


def convert():
    out = dest / "thinker.tmp"
    w = metadata(out)
    jobs = {}
    pos = 0
    for name, source, shape, q in layout():
        size = nbytes(shape, q)
        w.add_tensor_info(name + ".weight", shape, np.float32, size, raw_dtype=q)
        assert size % 32 == 0
        for i in range(shape[0] if len(shape) == 3 else 1):
            key = "thinker." + source.format(i) + ".weight"
            jobs[key] = (pos + i * nbytes(shape[-2:], q), shape[-2:], q)
        pos += size
    assert set(jobs) == {
        k for k in idx if k.startswith(("thinker.model.", "thinker.lm_head."))
    }
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    base = (w.fout[0].tell() + 31) // 32 * 32
    w.close()
    print("GGUF bytes", pos + base, "tensors", len(jobs), flush=True)
    remaining = set(idx.values())
    with out.open("r+b") as g, cf.ThreadPoolExecutor(10) as pool:
        g.truncate(base + pos)
        while remaining:
            available = [
                x
                for x in sorted(remaining)
                if (src / x).exists()
                and (src / x).stat().st_size == manifest[x]["Size"]
            ]
            if not available:
                raise ValueError(f"Missing or incomplete shards: {sorted(remaining)}")
            name = available[0]
            file = src / name
            print(time.ctime(), "checking", name, flush=True)
            with file.open("rb") as f:
                if (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    != manifest[name]["Sha256"]
                ):
                    raise ValueError(f"Invalid checksum: {name}")
                f.seek(0)
                size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(size))
            if name.startswith("model-00001-"):
                audio(file)
            mm = np.memmap(file, dtype=np.uint16, mode="r", offset=8 + size)
            todo = []
            for key, x in header.items():
                if key not in jobs:
                    continue
                offset, shape, q = jobs.pop(key)
                assert (
                    idx[key] == name
                    and x["dtype"] == "BF16"
                    and tuple(x["shape"]) == shape
                )
                begin, end = x["data_offsets"]
                arr = mm[begin // 2 : end // 2].reshape(shape)
                # Bound peak RAM for embedding and output tensors.
                step = 4096 if len(shape) == 2 else shape[0]
                for i in range(0, shape[0], step):
                    todo.append(
                        (
                            base + offset + i * nbytes((shape[-1],), q),
                            arr[i : i + step],
                            q,
                        )
                    )
            for j in range(0, len(todo), 20):
                pending = [
                    (o, pool.submit(pack, a, qt)) for o, a, qt in todo[j : j + 20]
                ]
                for o, future in pending:
                    g.seek(o)
                    g.write(future.result())
            g.flush()
            remaining.remove(name)
            print(
                time.ctime(), "converted", name, len(remaining), "remaining", flush=True
            )
    assert not jobs
    out.replace(dest / "thinker.gguf")
    print("Done", flush=True)


if __name__ == "__main__":
    convert()
