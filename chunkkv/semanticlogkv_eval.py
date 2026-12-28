"""ChunkKV behind SemanticLogKV's ``LogKVLM``: same loading, requests, scoring and metrics."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from .model import ChunkKVModel
from .settings import POSITION_BYTES, ChunkKVSettings


def compression_snapshot(model, processed_tokens):
    """Adapt metric collection locally; never register hooks in the reference package."""
    from chunkkv._vendor.semanticlogkv.litgpt.kv_compression import _with_ratios, cache_compression_snapshot

    if isinstance(model, ChunkKVModel):
        return _with_ratios(model.kv_compression_snapshot(processed_tokens))
    return cache_compression_snapshot(model, processed_tokens)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checkpoint_keys(checkpoint_dir, model):
    """The reference loader uses strict=False; fail instead of keeping random weights."""
    state = torch.load(Path(checkpoint_dir) / "lit_model.pth", map_location="cpu", mmap=True, weights_only=False)
    state = state.get("model", state)
    expected, found = set(model.state_dict()), set(state)
    if expected != found:
        raise ValueError(f"Checkpoint keys differ from the LitGPT model: missing={sorted(expected - found)[:5]}, "
                         f"unexpected={sorted(found - expected)[:5]}")


def kv_bytes_per_token(config, dtype) -> int:
    """K and V of one token across all layers and KV groups, as stored by ChunkKV."""
    return config.n_layer * config.n_query_groups * 2 * config.head_size * torch.empty((), dtype=dtype).element_size()


def make_chunkkv_lm(evaluator, options):
    """Implement the reference LM interface, inheriting its request and scoring methods.

    ``options`` holds ChunkKVSettings fields; ``budget: "logkv"`` sizes the prompt
    budget from the persistent cache bytes of the experiment's LogKV cache, ``budget_bytes``
    from a given byte total: the most entries per layer whose K/V across the KV groups and, when streaming,
    the shared int64 position fit it.
    """
    class ChunkKVLM(evaluator.LogKVLM):
        model_backend = "chunkkv"

        def __init__(self, checkpoint_dir, device="cuda", config_overrides=None,
                     log_kv_dense_mode=False, swa_window_size=None, **kwargs):
            if log_kv_dense_mode or swa_window_size is not None:
                raise ValueError("ChunkKV cannot be combined with LogKV dense/SWA switches")
            if set(config_overrides or {}) not in ({"block_size"}, {"block_size", "rope_adjustments"}):
                raise ValueError("ChunkKV requires the shared block_size and optional RoPE adjustments")
            # The reference constructor loads tokenizer, LitGPT config and weights;
            # dense mode only means it skips LogKV-specific model setup.
            super().__init__(checkpoint_dir, device=device, config_overrides=config_overrides,
                             log_kv_dense_mode=True, **kwargs)
            if hasattr(evaluator, "_checkpoint_file_for_loading"):
                # The niahLogKV runtime validates keys while loading the resolved checkpoint.
                from ._vendor.niahlogkv.litgpt.model import CausalSelfAttention
            else:
                from ._vendor.semanticlogkv.litgpt.model import CausalSelfAttention
                verify_checkpoint_keys(checkpoint_dir, self.model)
            dtype = next(self.model.parameters()).dtype
            per_token = kv_bytes_per_token(self.config, dtype)
            method_options = dict(options)
            self.suffix_reserve = method_options.pop("suffix_reserve", None)
            self.turn_reserve = method_options.pop("turn_reserve", None)
            self.query_agnostic = self.suffix_reserve is not None
            self.prompt_info = None
            budget_bytes = method_options.pop("budget_bytes", None)
            expected_capacity = method_options.pop("expected_capacity", None)
            # A streaming layer also keeps one int64 position per entry (shared by its KV groups).
            per_entry = per_token + (self.config.n_layer * POSITION_BYTES if method_options.get("streaming") else 0)
            budget, source = method_options.get("budget"), "prompt_ratio"
            reference_bytes = None
            if budget == "logkv":
                reference_bytes = self._reference_logkv_bytes()
                budget, source = reference_bytes // per_entry, "logkv_persistent_bytes"
            elif budget == "bytes":
                reference_bytes = int(budget_bytes)
                budget, source = reference_bytes // per_entry, "budget_bytes"
            elif budget is not None:
                source = "explicit_tokens"
            if expected_capacity is not None and budget != expected_capacity:
                raise ValueError(f"Loaded model has capacity {budget}, expected {expected_capacity} entries per layer")
            settings = ChunkKVSettings(**{**method_options, "budget": budget})
            self.model = ChunkKVModel(self.model, settings, attention_type=CausalSelfAttention)
            self.log_kv_dense_mode, self.swa_window_size = False, None
            self.cache_budget = {
                "method": "ChunkKV", "allocation": "dynamic", "persistent_cache_bytes": None,
                "budget_source": source, "prompt_budget_tokens": settings.budget,
                "prompt_budget_bytes": settings.budget * per_token if settings.budget else None,
                "bytes_per_token": per_token, "reference_logkv_bytes": reference_bytes,
                "decode_tokens": "appended uncompressed after the compressed prompt",
                "chunkkv": settings.as_dict(),
            }
            if settings.streaming:
                # Every layer holds at most `budget` entries for the whole request, decode steps included.
                allocated = 0
                for attn in self.model.attentions:
                    attn.allocate_stream_cache()
                    allocated += sum(t.untyped_storage().nbytes() for t in (attn.keys, attn.values, attn.positions))
                if allocated != settings.budget * per_entry:
                    raise RuntimeError("Streaming KV storage differs from its configured byte budget")
                dense_bytes = self.model.max_seq_length * per_token
                self.cache_budget.update(
                    allocation="fixed", persistent_cache_bytes=allocated, bytes_per_entry=per_entry,
                    entries_per_layer=[settings.budget] * self.config.n_layer,
                    decode_tokens="selected with the prompt: the budget holds throughout",
                    dense_cache_bytes=dense_bytes, dense_persistent_cache_bytes=dense_bytes,
                    dense_reference_window_tokens=self.model.max_seq_length,
                    allocated_fraction_of_dense=allocated / dense_bytes,
                    kv_byte_compression_factor=dense_bytes / allocated,
                    kv_byte_retention_ratio=allocated / dense_bytes, kv_byte_saving_ratio=1 - allocated / dense_bytes,
                )
                if self.query_agnostic:
                    self.cache_budget.update(query_visibility="query_agnostic", suffix_reserve=self.suffix_reserve,
                                             turn_reserve=self.turn_reserve, decode_tokens="append after frozen document")
                if reference_bytes is not None:
                    if not 0 <= reference_bytes - allocated < per_entry:
                        raise RuntimeError("ChunkKV allocation does not match the reference byte budget")
                    self.cache_budget.update(target_cache_bytes=reference_bytes,
                                             reference_fraction_of_dense=reference_bytes / dense_bytes,
                                             unused_reference_bytes=reference_bytes - allocated)
                if evaluator._is_main():
                    print(f"🧮 ChunkKV | {settings.budget} entries/layer | {allocated} B | "
                          f"{dense_bytes / allocated:.2f}× vs. full KV")
            elif evaluator._is_main():
                print(f"🧮 ChunkKV cache budget: {self.cache_budget}")

        def _encode_request(self, req, output_tokens, kind):
            from .boundary import encode

            ids, suffix, boundary, prefix = encode(self, req, req.args[0])
            task = getattr(req, "task_name", None) or "unknown"
            needed = prefix + suffix + output_tokens
            if needed > self.suffix_reserve or needed >= self.model.max_seq_length:
                raise ValueError(f"{task}: question and output need {needed} tokens, exceeding KV reserve or window")
            original = len(ids)
            keep = self.model.max_seq_length - output_tokens
            if original > keep:
                # Only the document may lose its start. Math.Find repeats a question before it.
                ids = np.concatenate((ids[:prefix], ids[prefix - keep:])) if prefix else ids[-keep:]
                self._warn_truncation(kind, keep)
            self._set_prompt(task, boundary, ids[prefix:len(ids) - suffix], prefix, suffix)
            return ids, original

        def _set_prompt(self, task, boundary, doc, prefix, suffix):
            self.prompt_info = dict(task=task, boundary=boundary, question_prefix_tokens=prefix,
                                    question_suffix_tokens=suffix, isolated_question_prefix=bool(prefix),
                                    query_visibility="last_token" if boundary == "last_token" else "query_agnostic",
                                    document_sha256=hashlib.sha256(np.asarray(doc, dtype="<i8")).hexdigest())

        def _forward(self, tokens, start, lm_head_start):
            if start or self.prompt_info is None:
                return super()._forward(tokens, start, lm_head_start)
            info = self.prompt_info
            prefix, suffix = info["question_prefix_tokens"], info["question_suffix_tokens"]
            # The final prompt row predicts the first target, including for teacher forcing.
            cut = lm_head_start + 1 - suffix
            if not 0 <= prefix < cut <= tokens.numel():
                raise ValueError("Expected a nonempty document before the question")
            reserve = self.turn_reserve if info["boundary"] == "turn_separator" else self.suffix_reserve
            self.model.begin_document(reserve)
            # ChunkKV streams internally. Suppress the LM head for every document chunk.
            length = cut - prefix
            out = self.model(tokens[None, prefix:cut], input_pos=torch.arange(length, device=tokens.device),
                             lm_head_start=length if suffix else length - 1)
            self.model.freeze_document()
            if prefix:
                self.model.isolated_prefix_length = prefix
                self.model.isolate_prefix = True
                try:
                    self.model(tokens[None, :prefix], input_pos=torch.arange(length, cut, device=tokens.device),
                               lm_head_start=prefix)
                finally:
                    self.model.isolate_prefix = False
            if cut == tokens.numel():
                return out
            rest = super()._forward(tokens[cut:], cut, max(0, lm_head_start - cut))
            return rest if suffix else torch.cat((out, rest), dim=1)

        def _reference_logkv_bytes(self):
            """Allocate the experiment's LogKV cache once, as SWA budget matching does."""
            self.log_kv_dense_mode = False
            try:
                super()._set_eval_cache()
                return self.cache_budget["persistent_cache_bytes"]
            finally:
                self.model.clear_kv_cache()
                self.log_kv_dense_mode, self._eval_cache_ready = True, False

        def _set_eval_cache(self):
            self.model.reset_cache()

        def _reset_eval_cache(self):
            self.prompt_info = None
            if self.model.settings.streaming:
                self.model.reset_cache()
                self.model.processed = None
            else:
                self.model.release_cache()

    return ChunkKVLM
