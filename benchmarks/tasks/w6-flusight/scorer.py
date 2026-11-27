"""Pass forecast distributions to the official FluSight scoring functions."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

from rawbench_scorer import number, read_units

HERE = Path(__file__).resolve().parent
R_HOME = HERE.parents[2] / "downloads" / "wave4-h5" / "flu-r" / "lib" / "R"


def valid_forecast(answer):
    return (
        isinstance(answer, list)
        and len(answer) == 23
        and all(type(value) in (int, float) and 0 <= value and math.isfinite(value) for value in answer)
        and all(a <= b for a, b in zip(answer, answer[1:]))
    )


def main(input_file, output_file):
    payload = json.loads(input_file.read_text(encoding="utf-8"))
    units = read_units(payload)
    positions = {item_id: index for index, item_id in enumerate(units, start=1)}
    rows = []
    for unit in units.values():
        baseline = json.loads(unit["meta"]["baseline_quantiles"])
        truth = unit["key"]
        peers = json.loads(unit["meta"]["peer_wis"])
        if not valid_forecast(baseline) or not valid_forecast(truth) or truth.count(truth[0]) != len(truth):
            raise ValueError(f"Invalid source forecast or truth for {unit['item_id']}")
        if not peers or any(number(value) < 0 for value in peers.values()):
            raise ValueError(f"Invalid source WIS for {unit['item_id']}")
        answer = unit["answer"]
        rows.append({
            "observed": truth[0],
            "answer": answer if valid_forecast(answer) else baseline,
            "baseline": baseline,
            "peers": peers,
        })

    draws = payload.get("resamples", [])
    if not isinstance(draws, list) or any(
        not isinstance(draw, list)
        or len(draw) != len(units)
        or any(item_id not in positions for item_id in draw)
        for draw in draws
    ):
        raise ValueError("Each resample must contain known item IDs and match the sample size")
    payload = {
        "rows": rows,
        "resamples": [[positions[item_id] for item_id in draw] for draw in draws],
    }
    prepared_input = input_file.with_name("flusight-input.json")
    prepared_input.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    subprocess.run(
        [str(R_HOME / "bin" / "exec" / "R"), "--slave", "--vanilla",
         "-f", str(HERE / "score-flusight.R"), "--args",
         str(prepared_input), str(output_file)],
        env={**os.environ, "R_HOME": str(R_HOME)},
        check=True,
    )


if __name__ == "__main__":
    try:
        main(*map(Path, sys.argv[1:]))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"FluSight scorer: {error}", file=sys.stderr)
        raise SystemExit(1) from None
