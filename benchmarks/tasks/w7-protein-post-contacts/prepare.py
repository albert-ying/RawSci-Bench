"""Build the sequence records and contact keys from pinned PDBx/mmCIF files."""
import csv
import hashlib
import gzip
import sys
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB.MMCIF2Dict import MMCIF2Dict

FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / 'source'
START_DATE = '2026-07-01'
END_DATE = '2026-11-25'
SEED = 20261123
SAMPLE = 40
LICENSE = ('Data files contained in the PDB archive are available under the CC0 1.0 '
           'Universal (CC0 1.0) Public Domain Dedication.')
PDB_DOI = 'https://doi.org/10.2210/pdb'
COORDINATES = 'https://files.rcsb.org/download/'
COMPARABILITY = (
    'The initial wwPDB release from 2026-07-01 through 2026-11-25 inclusive is the '
    'date criterion. The previous collection-date requirement was dropped because '
    'the archive first makes the deposited coordinates public on initial release. '
    'Diffraction collection and deposition dates are retained as provenance. '
    'See the wwPDB release policy (https://www.wwpdb.org/documentation/policy). '
    'This date check concerns availability of PDB coordinates. Earlier publications '
    'and templates can still provide structural information. '
    'Anthropic lists the Claude Opus 5.5 training data cutoff as “Jun 2026” '
    '(https://platform.claude.com/docs/en/models/opus-5-5/overview). OpenAI lists the GPT-6.2 Sol '
    'knowledge cutoff as “Jun 01, 2026” '
    '(https://developers.openai.com/api/docs/models/gpt-6.2-sol). Google DeepMind lists the '
    'Gemini 4 Neon knowledge cutoff as “March 2026” '
    '(https://deepmind.google/models/model-cards/gemini-4-neon/). '
    'The exploratory primary metric is mean per-chain exact contact-set F1 (pair_f1). '
    'Contact geometry follows CASP12 (https://doi.org/10.1002/prot.25407). '
    'The same sampled chains and contact keys are used for the sequence view, the '
    'question-only view, the within-chain sequence shuffle and the all-noncontact baseline. '
    'Invalid answers and submitted abstentions score zero. Compare scores only when all '
    '40 chains are included in each view or control. The specialist score is null.'
)


def contact_atoms(cif, sequence):
    """Use one observed contact atom per label position and maximal occupancy."""
    cols = ('group_PDB', 'label_atom_id', 'label_alt_id', 'label_comp_id',
            'label_asym_id', 'label_seq_id', 'Cartn_x', 'Cartn_y', 'Cartn_z',
            'occupancy', 'pdbx_PDB_model_num')
    atoms = defaultdict(dict)
    for group, atom, alt, residue, chain, pos, x, y, z, occ, model in zip(
            *(cif[f'_atom_site.{column}'] for column in cols), strict=True):
        if group != 'ATOM' or model != '1' or pos in {'.', '?'}:
            continue
        if atom != ('CA' if residue == 'GLY' else 'CB') or float(occ) <= 0:
            continue
        position = int(pos)
        if protein_letters_3to1.get(residue) != sequence[position - 1]:
            continue
        rank = (-float(occ), alt not in {'.', '?'}, alt)
        incumbent = atoms[chain].get(position)
        if incumbent is None or rank < incumbent[0]:
            coordinates = (float(x), float(y), float(z))
            assert all(map(math.isfinite, coordinates))
            atoms[chain][position] = (rank, coordinates)
    return atoms


def longest_segment(atoms):
    segments = []
    for chain, positions in atoms.items():
        for _, run in itertools.groupby(enumerate(sorted(positions)), key=lambda pair: pair[1] - pair[0]):
            segment = [position for _, position in run]
            if 70 <= len(segment) <= 400:
                segments.append((chain, segment[0], segment[-1]))
    return min(segments, key=lambda segment: (-(segment[2] - segment[1]), segment[0], segment[1]),
               default=None)


def date_values(values):
    return sorted(day[:10] for day in values if day and day not in {'.', '?'})


def make_record(path, entry, membership):
    with gzip.open(path, 'rt') as handle:
        cif = MMCIF2Dict(handle)
    entry_id = entry['rcsb_id']
    dates = entry['rcsb_accession_info']
    release = dates['initial_release_date'][:10]
    deposition = dates['deposit_date'][:10]
    detectors = entry['diffrn_detector'] or []
    collection = date_values(d['pdbx_collection_date'] for d in detectors)
    cif_collection = date_values(cif.get('_diffrn_detector.pdbx_collection_date', []))
    assert cif['_entry.id'] == [entry_id], entry_id
    assert cif['_pdbx_database_status.recvd_initial_deposition_date'] == [deposition], entry_id
    assert min(cif['_pdbx_audit_revision_history.revision_date']) == release, entry_id
    assert cif_collection == collection, entry_id
    assert START_DATE <= release <= END_DATE, entry_id
    assert cif['_exptl.method'] == ['X-RAY DIFFRACTION'], entry_id
    assert cif['_entity_poly.type'] == ['polypeptide(L)'], entry_id
    entity = entry['polymer_entities'][0]
    sequence = ''.join(cif['_entity_poly.pdbx_seq_one_letter_code_can'][0].split())
    assert len(sequence) == entity['entity_poly']['rcsb_sample_sequence_length'], entry_id
    assert 70 <= len(sequence) <= 400, entry_id
    if set(sequence) - set(protein_letters_3to1.values()):
        return 'noncanonical full sequence', None
    atoms = contact_atoms(cif, sequence)
    segment = longest_segment(atoms)
    if segment is None:
        return 'no resolved segment of 70–400 residues', None
    chain, start, end = segment
    record_sequence = sequence[start - 1:end]
    points = [atoms[chain][pos][1] for pos in range(start, end + 1)]
    pairs = [(i + 1, j + 1) for i, point in enumerate(points)
             for j in range(i + 24, len(points)) if math.dist(point, points[j]) < 8]
    pair_count = (len(points) - 24) * (len(points) - 23) // 2
    if not 0 < len(pairs) < pair_count / 2:
        return 'no contacts or noncontact is not the majority', None
    labels = {label: auth for label, auth in zip(cif['_atom_site.label_asym_id'],
                                                cif['_atom_site.auth_asym_id'], strict=True)}
    evidence = {
        'entry': entry_id, 'chain_label_asym_id': chain, 'chain_auth_asym_id': labels[chain],
        'label_seq_start': start, 'label_seq_end': end, 'residues': len(record_sequence),
        'contacts': len(pairs), 'noncontacts': pair_count - len(pairs), 'collection_dates': collection,
        'deposited': deposition, 'first_released': release,
        'release_url': f'{PDB_DOI}{entry_id.lower()}/pdb',
        'archive_metadata_url': f'https://data.rcsb.org/rest/v1/core/entry/{entry_id}',
        'coordinate_url': f'{COORDINATES}{entry_id}.cif.gz',
        'coordinate_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'coordinate_revision': [dates['major_revision'], dates['minor_revision']],
        'prior_archive_group': membership, 'earlier_group_hits': 0,
    }
    return 'eligible', {
        'row': {'id': entry_id, 'sequence': record_sequence, 'contacts': json.dumps(pairs, separators=(',', ':'))},
        'evidence': evidence, 'full_sequence': sequence,
    }


def source_files(folder, source):
    files = []
    for path in sorted(source.rglob('*')):
        if path.is_file() and not path.name.startswith('.'):
            with path.open('rb') as handle:
                digest = hashlib.file_digest(handle, 'sha256').hexdigest()
            files.append({'path': str(path.relative_to(folder)), 'sha256': digest})
    return files


def format_comparability(evidence, summary, homolog):
    lines = []
    for item in evidence:
        collection = ', '.join(item['collection_dates']) or 'unrecorded'
        lines.append(
            f'{item["entry"]} {item["chain_label_asym_id"]}, “{item["release_quote"]}” '
            f'({item["release_url"]}), diffraction collection {collection}'
        )
    return (
        COMPARABILITY + f' The RCSB PDB release window contained {summary["window_entries"]:,} entries. '
        f'{summary["eligible_chains"]} eligible chains remained before sampling. The frozen sampler '
        f'selected {len(evidence)} chains from {len({item["entry"] for item in evidence})} distinct '
        f'structures with seed {SEED}. The sampled structures had no earlier member of their '
        'RCSB 100% sequence group. '
        f'Local {homolog["software"]} detected earlier PDB protein SEQRES matches at strictly '
        'greater than 80% aligned identity, at least 80% query coverage, and E≤1e-5 for '
        f'{homolog["earlier_matching_chains_full"]}/{len(evidence)} full deposited chains and '
        f'{homolog["earlier_matching_chains_segment"]}/{len(evidence)} presented segments. '
        'The reference was limited to structures initially released through 2026-06-30 '
        '(https://files.rcsb.org/pub/pdb/derived_data/pdb_seqres.txt.gz). '
        'See source/release-only/homolog-summary.json for per-chain results. '
        'Initial releases and recorded diffraction collection dates for sampled chains follow. '
        + '. '.join(lines) + '.'
    )


def write_inputs(folder, pool):
    with (folder / 'records.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ['id', 'sequence', 'contacts'])
        writer.writeheader()
        writer.writerows(item['row'] for item in pool)


def main(folder=FOLDER):
    source = folder / 'source' / 'release-only'
    bundle = json.loads((source / 'sampled-chain-evidence.json').read_text())
    summary = json.loads((source / 'eligibility-summary.json').read_text())
    homolog = json.loads((source / 'homolog-summary.json').read_text())
    with (folder / 'records.csv').open(newline='') as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    assert count == summary['eligible_chains']
    assert len(bundle) == homolog['unit_count'] == SAMPLE
    (folder / 'source_evidence.json').write_text(json.dumps(bundle, indent=2) + '\n')
    card = {
        'id': FOLDER.name, 'version': '2', 'title': 'Long-range protein contacts from sequence',
        'domain': 'Sequences', 'record_type': 'protein_seq', 'question': 'infer', 'track': 'direct',
        'source': {'name': 'Worldwide Protein Data Bank',
                   'url': 'https://www.wwpdb.org/',
                   'data_url': 'https://search.rcsb.org/',
                   'licence': LICENSE, 'access': 'public', 'retrieved': '2026-11-25',
                   'files': source_files(folder, source)},
        'unit': 'One resolved segment of a protein chain',
        'context': ('The amino acid sequence is written from N to C terminus in one-letter codes. '
                    'Number the first residue in the sequence as 1. Consider pairs separated by '
                    'at least 24 positions. Two residues contact each other if their beta carbons '
                    'are less than 8 angstroms apart. Use the alpha carbon for glycine.'),
        'question_text': 'Which residue pairs in this segment are in contact in the folded structure?',
        'observations': [{'kind': 'text', 'name': 'Amino acid sequence', 'column': 'sequence'}],
        'target': {'type': 'index_pairs', 'column': 'contacts'},
        'metric': {'id': 'pair_f1', 'direction': 'higher'},
        'split': {
            'kind': 'adapter_defined',
            'description': 'Eligible protein chain segments from PDB structures first released after June 2026',
            'rule': ('Require PDB initial release 2026-07-01 through 2026-11-25 inclusive. '
                     'Use single-polypeptide-entity X-ray entries with resolution at most 2.5 '
                     'angstroms and full deposited sequence length 70 to 400. Exclude pathogenic, '
                     'viral and venom or toxin sources, and entries with earlier members of their '
                     'RCSB 100% sequence group. Use the longest contiguous segment with all contact '
                     'atoms, then the lowest label asym ID and start position. Retain one record per '
                     'distinct presented sequence, ordered by PDB ID. Draw 40 entries without '
                     'replacement using the frozen sampler and seed 20261123.'),
            'test_units_total': count, 'sample': SAMPLE, 'seed': SEED,
        },
        'bars': {'specialist': None, 'human': None,
                 'floor': {'kind': 'Majority pair class predicts no contacts', 'score': 0,
                           'answers': {'strategy': 'constant', 'value': 'none'}}},
        'comparability': format_comparability(bundle, summary, homolog),
    }
    (folder / 'card.json').write_text(json.dumps(card, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else FOLDER)
