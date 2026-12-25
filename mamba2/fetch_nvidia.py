"""Prepare NVIDIA's original Megatron archive and matching fast tokenizer, offline after download."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from unused.long_eval_download import sha256

REPO = "nvidia/mamba2-8b-3t-4k"
REVISION = "b915550c63ba9359f88f44d1f6a600d85af27302"
MODEL = "release/mp_rank_00/model_optim_rng.pt"
SPM = "mt_nlg_plus_multilingual_ja_zh_the_stack_frac_015_256k.model"
FILES = {
    MODEL: (16474189490, "47c2766f6aad89d73beafbeaecb334aab902d7370906d081764a90bb7a8bbbcb"),
    SPM: (4573028, "5862e2f71caf762bc9845662be5fec2867deb58d874568235a02a36c5111cd09"),
}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "generation_config.json")
DEFAULT_DIR = "/home/ma-user/work/bucket-pangu-green/lihourun/checkpoints/nvidia/mamba2-8b-3t-4k"


def prepare_tokenizer(folder):
    # GPTSentencePieceTokenizer calls encode_as_ids without BOS, EOS or cleanup.
    # The pinned SPM uses identity normalization, dummy prefix and byte fallback.
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers
    from transformers.convert_slow_tokenizer import generate_merges, import_protobuf

    proto = import_protobuf().ModelProto.FromString((folder / SPM).read_bytes())
    vocab = {p.piece: i for i, p in enumerate(proto.pieces)}
    scores = [(p.piece, p.score) for p in proto.pieces if p.type == 1]
    merges = generate_merges(vocab, scores)
    tokenizer = Tokenizer(models.BPE(vocab, merges, unk_token="<unk>", byte_fallback=True, fuse_unk=True))
    # AddedToken also normalizes its own match string. Do not make the dummy
    # prefix part of the 1000 infilling markers embedded inside documents.
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.Prepend("▁"), normalizers.Replace(Regex(r"^▁(?=<extra_id_[0-9]{1,3}>\z)"), ""),
        normalizers.Replace(" ", "▁"),
    ])
    tokenizer.add_tokens([p.piece for p in proto.pieces if p.type == 4])
    tokenizer.decoder = decoders.Sequence([
        decoders.Replace(Regex(r"^(?:<pad>|<s>|</s>)$"), ""),
        decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(), decoders.Strip(" ", 1, 0),
    ])
    for text, expected in (("hello", [41533]), (" world", [251490, 1349]),
                           ("Hi\n   \tword", [12045, 14, 3675, 13, 4160]),
                           ("Hello<extra_id_3> abc", [19505, 255003, 85416]),
                           ("a🙂\n\n🗝abc", [261, 253048, 14, 14, 244, 163, 155, 161, 41234])):
        if tokenizer.encode(text).ids != expected or tokenizer.decode(expected) != text:
            raise ValueError(f"Tokenizer disagrees with NVIDIA SentencePiece on {text!r}")
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "clean_up_tokenization_spaces": False, "add_bos_token": False,
    }))
    (folder / "generation_config.json").write_text(json.dumps({"bos_token_id": 2, "eos_token_id": 3, "pad_token_id": 0}))


def prepare(folder):
    from unused.fetch_progress import ProgressLines
    from unused.long_eval_download import download_plain

    folder.mkdir(parents=True, exist_ok=True)
    # Convert before starting the 16 GB transfer so a missing preparation
    # dependency fails immediately. The offline job only needs tokenizer.json.
    info = SimpleNamespace(sha=REVISION, siblings=[
        SimpleNamespace(rfilename=name, size=size, lfs={"sha256": digest})
        for name, (size, digest) in FILES.items()
    ])
    with ProgressLines(folder / "download.log") as log:
        download_plain(REPO, SPM, folder, log, model_info=info)
        prepare_tokenizer(folder)
        download_plain(REPO, MODEL, folder, log, model_info=info)
    meta = dict(repo=REPO, revision=REVISION, sha256={name: digest for name, (_, digest) in FILES.items()})
    meta["sha256"].update({name: sha256(folder / name) for name in TOKENIZER_FILES})
    (folder / "nvidia.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Prepared {REPO}@{REVISION} in {folder}")


def file_stamps(folder):
    # Eval.sh validates the archive once per node. Detect changes before each
    # stage without reading 16 GB again from every GPU worker on the same host.
    stamps = {}
    for name in (*FILES, *TOKENIZER_FILES, "nvidia.json"):
        st = (folder / name).stat()
        stamps[name] = [st.st_size, st.st_mtime_ns]
    return stamps


def verify(folder):
    meta = json.loads((folder / "nvidia.json").read_text())
    if (meta["repo"], meta["revision"]) != (REPO, REVISION):
        raise ValueError("Expected the pinned NVIDIA pure Mamba-2 8B checkpoint")
    stamps = file_stamps(folder)
    checked = os.getenv("NVIDIA_VERIFIED_FILES")
    if checked and json.loads(checked) != stamps:
        raise ValueError("Prepared NVIDIA files changed after launch")
    for name in (*FILES, *TOKENIZER_FILES):
        digest = meta["sha256"][name]
        path = folder / name
        if name in FILES and (path.stat().st_size, digest) != FILES[name]:
            raise ValueError(f"Unexpected release file or revision: {path}")
        if not checked and sha256(path) != digest:
            raise ValueError(f"SHA256 mismatch: {path}")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=os.environ.get("NVIDIA_MAMBA_DIR") or DEFAULT_DIR)
    parser.add_argument("--verify", action="store_true", help="Verify a prepared offline directory only")
    args = parser.parse_args()
    if args.verify:
        os.environ.pop("NVIDIA_VERIFIED_FILES", None)
        before = file_stamps(args.out)
        verify(args.out)
        if file_stamps(args.out) != before:
            raise ValueError("NVIDIA files changed during verification")
        print(json.dumps(before))
    else:
        prepare(args.out)
