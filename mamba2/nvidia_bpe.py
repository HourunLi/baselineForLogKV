"""Safe text boundaries for the converted NVIDIA 256K SentencePiece vocabulary."""
import hashlib
import re


# SHA256 of the fast backend's serialized JSON from fetch_nvidia.prepare_tokenizer
# (transformers 4.51.3, tokenizers 0.21.4). Other versions can safely fall back.
_BACKEND_SHA256 = "b87f2feff268c9fadaaee26482723991a0178115b17789f5c05c9d1cf192e65d"
_BOUNDARY = re.compile(r"(?<=[^ ▁]) ")


def is_nvidia_bpe(tokenizer):
    from transformers import PreTrainedTokenizerFast

    if type(tokenizer) is not PreTrainedTokenizerFast or tokenizer.vocab_size != 256000:
        return False
    state = tokenizer.backend_tokenizer.__getstate__()
    return isinstance(state, bytes) and hashlib.sha256(state).hexdigest() == _BACKEND_SHA256


def nvidia_bpe_chunks(text):
    # Only all-space pieces contain a noninitial ▁. The next dummy prefix replaces
    # the first space of the run. Never isolate an infilling marker (up to 14 chars).
    start = 0
    while match := _BOUNDARY.search(text, start + 65536, len(text) - 15):
        yield text[start:match.start()]
        start = match.end()
    yield text[start:]
