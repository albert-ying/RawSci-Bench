"""Align official BEND BED intervals, HDF5 labels and the human GRCh38 assembly."""
import csv
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

from Bio import SeqIO
import h5py
import numpy as np


FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "source"
ERDA = "https://sid.erda.dk/share_redirect/aNQa0Oz2lY/"
GITHUB = "https://raw.githubusercontent.com/frederikkemarin/BEND/main/"
PAPER = "https://arxiv.org/html/2311.12570v2"
UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/"
URLS = {
    "README.md": GITHUB + "README.md",
    "trainer.py": GITHUB + "bend/utils/task_trainer.py",
    "paper.html": PAPER,
    "LICENSE": ERDA + "LICENSE",
    "gene_finding.bed": ERDA + "data/gene_finding/gene_finding.bed",
    "gene_finding.hdf5": ERDA + "data/gene_finding/gene_finding.hdf5",
    "sequences.py": GITHUB + "bend/utils/sequences.py",
    "sequtils.py": GITHUB + "bend/io/sequtils.py",
    "embed.yaml": GITHUB + "conf/embedding/embed.yaml",
    "hg38.2bit": UCSC + "hg38.2bit",
    "ucsc-README.txt": UCSC + "README.txt",
}
LICENSE = ("This work is licensed under the Creative Commons Attribution 4.0 "
           "International License.")


def prepare():
    with (SOURCE / "gene_finding.bed").open() as handle:
        intervals = list(csv.DictReader(handle, delimiter="\t"))
    rows, counts = [], Counter()
    with h5py.File(SOURCE / "gene_finding.hdf5") as label_file, (SOURCE / "hg38.2bit").open("rb") as genome:
        labels = label_file["labels"]
        reference = SeqIO.parse(genome, "twobit")
        assert len(labels) == len(intervals)
        for index, interval in enumerate(intervals):
            if interval["split"] != "test":
                continue
            start, end = int(interval["start"]), int(interval["end"])
            sequence = str(reference[interval["chromosome"]].seq[start:end]).upper()
            values = labels[index]
            assert len(sequence) == len(values) == end - start == int(interval["length"])
            assert set(sequence) <= set("ACGTN")
            allowed = [0, 1, 2, 3, 8] if interval["strand"] == "+" else [4, 5, 6, 7, 8]
            assert np.isin(values, allowed).all()
            key = "".join(str(int(label)) for label in values)
            counts.update(key)
            rows.append({"id": interval["transcript_id"], "split": interval["split"],
                         "sequence": sequence, "gene_states": key})
    assert len(rows) == 597
    assert len({row["id"] for row in rows}) == len(rows)
    majority, _ = counts.most_common(1)[0]
    for row in rows:
        row["majority"] = majority * len(row["sequence"])
    with (FOLDER / "records.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    files = []
    for name, url in sorted(URLS.items()):
        path = SOURCE / name
        with path.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        files.append({"path": str(path.relative_to(FOLDER)), "sha256": digest,
                      "url": url, "bytes": path.stat().st_size})
    report = {"source_files": files, "source_split_units": dict(Counter(r["split"] for r in intervals)),
              "test_position_count": dict(sorted(counts.items())), "majority_class": majority,
              "alignment_checks": "All 597 test intervals agree in BED, reference and label length. Strand-specific label sets checked."}
    (FOLDER / "source_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    card = {
        "id": FOLDER.name, "version": "1", "title": "Human gene finding",
        "domain": "Sequences", "record_type": "dna", "question": "infer", "track": "direct",
        "source": {"name": "BEND gene finding from GENCODE release 44", "url": PAPER,
                   "data_url": URLS["gene_finding.bed"], "licence": LICENSE,
                   "access": "public", "retrieved": "2026-11-25",
                   "files": [{k: f[k] for k in ("path", "sha256")} for f in files]},
        "unit": "One human reference DNA interval",
        "context": ("The DNA is written in increasing reference coordinate order. "
                    "The interval contains one protein-coding gene with flanking context. "
                    "The coding labels cover coding sequence including the start codon. "
                    "Untranslated and intergenic positions, and the stop codon, use the noncoding code."),
        "question_text": "Which gene structure state applies to each nucleotide of this human DNA interval?",
        "observations": [{"name": "DNA sequence", "kind": "text", "column": "sequence"}],
        "target": {"column": "gene_states", "type": "structured", "format": "text", "max_chars": 14000,
                   "instructions": ("Return one contiguous string of digits in the order of the DNA, "
                                    "with exactly one digit per nucleotide. "
                                    "Use 0 for forward coding, 1 for forward donor, 2 for forward intron, "
                                    "3 for forward acceptor, 4 for reverse coding, 5 for reverse donor, "
                                    "6 for reverse intron, 7 for reverse acceptor, and 8 for noncoding. "
                                    "A donor or acceptor code occupies the first or last intronic base, respectively, "
                                    "in the direction of transcription.")},
        "metric": {"id": "native", "name": "Pooled nucleotide MCC", "direction": "higher",
                   "best": 1.0, "missing": 0.0,
                   "scorer": {"argv": [".venv/bin/python", "-B", "scorer.py"], "aggregation": "pooled"}},
        "split": {"kind": "official", "description": "Official BEND GENCODE gene finding test rows.",
                  "test_units_total": len(rows), "sample": 40, "seed": 20261123},
        "bars": {"specialist": {"name": "AUGUSTUS", "score": 0.8, "url": PAPER + "#S5.T3",
                                "locator": "Table 3, Expert method row, Gene finding column",
                                "snippet": "0.80 Augustus"},
                 "floor": {"kind": "Full test split majority nucleotide class",
                           "answers": {"strategy": "column", "column": "majority"}, "score": 0.0},
                 "human": None},
        "comparability": ("Gene finding is the paper’s first task. The published specialist used the complete "
                          "official split and this conversion samples 40 official intervals. The released BED "
                          "and HDF5 agree on 597 test intervals. The scorer calls the trainer’s scikit-learn "
                          "MCC with pooled counts and retains all positions for invalid or missing answers. "
                          "No AUGUSTUS prediction file was identified in the public release. "
                          "Prompt redistribution is permitted under the data release’s CC BY 4.0 with attribution. "
                          "The UCSC reference download states NCBI places no restrictions on GenBank data use or distribution."),
    }
    (FOLDER / "card.json").write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    prepare()
