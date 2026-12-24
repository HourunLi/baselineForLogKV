"""Resolve 8B offline PPL sources using the established full-evaluation layout."""
import os
from pathlib import Path


def configure_ppl_sources(length: int) -> None:
    home = Path(os.environ["HF_HOME"])
    ultra = length >= 524288
    # Ulysses inherits this source from arc_v2_256k for every Books curve.
    books = home / "long_ppl_books_1m/emozilla--pg19"
    for key, default in (("LONG_PPL_DATA", home / "long_ppl_data/emozilla--pg19-test"),
                         ("LONG_PPL_BOOKS", books)):
        source = (os.getenv(key + "_1M") if ultra else None) or os.getenv(key) or default
        os.environ[key] = str(Path(source).expanduser().absolute())
