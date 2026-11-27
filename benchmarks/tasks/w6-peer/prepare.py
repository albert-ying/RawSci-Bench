"""Read the published fluorescence split without changing sequences or targets."""

import csv
import io
import math
from pathlib import Path
import pickle

import lmdb
import numpy as np


ROOT = Path(__file__).resolve().parent


class DataReader(pickle.Unpickler):
    allowed = {
        ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
        ("numpy", "ndarray"): np.ndarray,
        ("numpy", "dtype"): np.dtype,
    }

    def find_class(self, module, name):
        return self.allowed[module, name]


def unpack(data):
    return DataReader(io.BytesIO(data)).load()


def main():
    source = ROOT / "source/fluorescence/fluorescence_test.lmdb"
    with lmdb.open(str(source), readonly=True, lock=False) as env, env.begin() as txn:
        count = unpack(txn.get(b"num_examples"))
        if count != 27217:
            raise ValueError(f"Expected 27217 test records, found {count}")
        rows = []
        for index in range(count):
            entry = unpack(txn.get(str(index).encode()))
            sequence = entry["primary"]
            value = float(entry["log_fluorescence"].item())
            if (entry["num_mutations"] < 4 or len(sequence) != entry["protein_length"]
                    or not sequence.isascii() or not sequence.isalpha()
                    or not sequence.isupper() or not math.isfinite(value)):
                raise ValueError(f"Invalid official test entry {index}")
            rows.append((f"gfp-source-row-{index:05d}", sequence, value))
    with (ROOT / "records.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "sequence", "log_fluorescence"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
