"""Resolve 8B offline PPL sources using the established full-evaluation layout."""
import os
from pathlib import Path


def configure_ppl_sources(length: int) -> None:
    home = Path(os.environ["HF_HOME"])
    ultra = length >= 524288
    small_books = home / "long_ppl_books/emozilla--pg19"
    large_books = home / "long_ppl_books_1m/emozilla--pg19"
    books = large_books if ultra or not small_books.is_dir() else small_books
    for key, default in (("LONG_PPL_DATA", home / "long_ppl_data/emozilla--pg19-test"),
                         ("LONG_PPL_BOOKS", books)):
        source = (os.getenv(key + "_1M") if ultra else None) or os.getenv(key) or default
        os.environ[key] = str(Path(source).expanduser().absolute())
