"""Language models the satellite tasks load beyond upstream HO-FL's table (``ho_fl.config.SPECS``).

Upstream's ``ho_fl.model.load_model`` knows OPT-125m, Qwen2.5-1.5B and SmolLM3-3B and picks the block wrapper from a
fixed table; the rules keep that file as it is (brief v2, section 4.4). ``load_extra_model`` is the same loader for the
models listed here: the same dtypes, LoRA (rank 8 on the query and value projections), frozen backbone, tokenizer
settings and verbalizer tokens, with the block wrapper of the model's family.
"""
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..split import QwenPartition

# key: (Hugging Face identifier, revision, blocks, upstream-style cuts, block wrapper)
EXTRA_TEXT_MODELS = {
    # Qwen2.5-3B (added on 2026-12-05): T1's model family at SmolLM3-3B's depth (36 blocks), so that a result on the
    # larger text model can be told apart from the family of the model.
    "qwen3b": ("Qwen/Qwen2.5-3B", "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b", 36, [9, 18, 27], QwenPartition),
    # Qwen2.5-0.5B (added on 2026-12-05): the same family a third the size of T1's, the small end of the same scan
    "qwen05b": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", 24, [6, 12, 18], QwenPartition),
}


def load_extra_model(cfg):
    """``ho_fl.model.load_model`` for a model of ``EXTRA_TEXT_MODELS``: ``(peft model, wrapper, trainable
    parameters, tokenizer, verbalizer tokens)``."""
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.use_deterministic_algorithms(False)
    identifier, revision, depth, _, partition = EXTRA_TEXT_MODELS[cfg.model]
    source = cfg.model_path or identifier
    kwargs = dict(local_files_only=cfg.local_files_only, cache_dir=cfg.cache_dir)
    if not cfg.model_path:
        kwargs["revision"] = revision
    lm = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.bfloat16, attn_implementation="sdpa", **kwargs)
    assert lm.config.num_hidden_layers == depth
    lm.config.use_cache = False
    lm.gradient_checkpointing_disable()
    peft = get_peft_model(lm, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
                                         init_lora_weights=True, use_rslora=False, use_dora=False, fan_in_fan_out=False))
    peft.to(cfg.device)
    params = dict(sorted((n, p) for n, p in peft.named_parameters() if p.requires_grad))
    for param in params.values():
        param.data = param.data.float()
    assert all("lora_" in n and p.dtype == torch.float32 for n, p in params.items())
    assert all(p.dtype == torch.bfloat16 for p in peft.parameters() if not p.requires_grad)
    peft.eval()
    wrapper = partition(peft.get_base_model())
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    tokenizer.padding_side = tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ids = [tokenizer.encode(v, add_special_tokens=False) for v in cfg.verbalizers]
    assert all(len(v) == 1 for v in ids), ids
    tokens = torch.tensor([v[0] for v in ids], device=cfg.device)
    return peft, wrapper, params, tokenizer, tokens
