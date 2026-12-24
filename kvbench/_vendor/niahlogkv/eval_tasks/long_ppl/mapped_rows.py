"""Write one decoded document at a time to a process-local, memory-mapped Arrow stream."""
from contextlib import ExitStack
import mmap
import tempfile

import datasets
import pyarrow as pa


def mapped_rows(rows, split=None):
    # The datasets temp directory survives lazy reads and is removed at process exit.
    # BASELINE_PPL_SCRATCH spans all lengths and is reserved for compact token selections.
    directory = datasets.fingerprint.get_temporary_cache_files_directory()
    fingerprint = datasets.fingerprint.Hasher()
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".arrow", delete=False) as file:
        with ExitStack() as stack:
            schema = None
            for row in rows:
                fingerprint.update(row)
                batch = pa.RecordBatch.from_pylist([row], schema=schema)
                if schema is None:
                    schema = batch.schema
                    writer = stack.enter_context(pa.ipc.new_stream(file, schema))
                writer.write_batch(batch)
            if schema is None:
                raise ValueError("Empty long-document dataset")
        # Reading stream metadata seeks to every record header. Disable read-ahead
        # for those seeks only, or the kernel can page the entire corpus into RSS.
        file.flush()
        mapping = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        mapping.madvise(mmap.MADV_RANDOM)
        arrow = pa.ipc.open_stream(pa.py_buffer(mapping)).read_all()
        mapping.madvise(mmap.MADV_NORMAL)
    table = datasets.table.MemoryMappedTable(arrow, file.name)
    return datasets.Dataset(table, split=split, fingerprint=fingerprint.hexdigest())
