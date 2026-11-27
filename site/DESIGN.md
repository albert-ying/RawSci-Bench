# Design record for the benchmark site

Build: `python3 build_site.py` reads `../data/*.csv` and writes the single file `index.html` from `template.html`.
The display name of the benchmark is the constant `BENCH_NAME` in the first `<script>` of `template.html`.

## Reference

The redesign brief of 26 November 2026 names the register: Distill.pub, Anthropic Research, a Nature interactive
feature and Tufte. It asks for a serif display face, a clean sans and a tabular mono, a warm paper light mode and a
charcoal dark mode that follows `prefers-color-scheme` with a toggle, and a KPI strip above the fold.

A second brief on the same day relays Albert: "The website should make people understand at first glance what this
is doing, feel genuinely fancy, and showcase the benchmark results." It asks for a stage in the hero that shows one
raw record, the single model call and the score against published specialists, for six records on tabs that advance
every 7 s, and for a hairline coordinate grid behind the hero, a geometric sans, animated comparison bars and a
sticky bar. The register of the first brief stays.

## Tokens

All tokens are `:root` custom properties in `template.html`.

| Token | Light | Dark | Source |
|---|---|---|---|
| `--paper` | `#F6F2E9` | `#191817` | Warm paper and charcoal grounds asked for in the brief. The light value is `BG #EEEAE0` of `figures/nature_figure_utils.py`, lifted for screen. |
| `--ink` | `#181114` | `#EDE8DF` | `INK` of `figures/nature_figure_utils.py`. |
| `--ink-2`, `--ink-3`, `--rule`, `--band`, `--entry`, `--heat` | warm greys | warm greys | The `GRAY` ramp of `figures/nature_figure_utils.py`, adjusted to keep small text at 4.5:1 on the ground. |
| `--t1`, `--t2`, `--t3` | `#F8D7F0`, `#C25FAF`, `#692C5E` | `#4D2445`, `#944085`, `#E09BCF` | `PLUM` 100, 300 and 500 (dark mode 600, 400 and 200) of the same file. |
| `--accent` | `#692C5E` | `#E09BCF` | Same as `--t3`. The page has one accent. |
| `--claude`, `--gpt`, `--gemini` | `#C2634A`, `#4A7CB3`, `#3E9179` | `#DA9A87`, `#8CADD2`, `#93C9B8` | Rust, blue and sage of the paper's figures (`figures/make_figures.py`, `COLOR`). |
| `--serif` | Iowan Old Style, Palatino | same | Serif display asked for in the brief. System faces keep the file self-contained. |
| `--sans` | Avenir Next, then Segoe UI and the system sans | same | Geometric sans asked for in the second brief. A system face keeps the file self-contained. |
| `--mono` | system mono | same | Tabular mono asked for in the brief. |
| `--stage`, `--stage-line`, `--shadow` | `#FCFAF5`, `#C9C1B2`, soft drop with a white top edge | `#201E1D`, `#4E4843`, deep drop with a faint top edge | Raised ground, 1 px border and depth of the stage, asked for in the second brief. The stage is the only raised container on the page. |
| `--grid` | ink at 6% | paper ink at 5% | Hairline coordinate grid behind the hero, 28 px pitch, faded out with a radial mask. |
| `--tint`, `--t1-bg`, `--t2-bg` | hover grey, `--t1` at 60%, `--t2` | same rule | Hover and selected row of the knowledge-source table and the border of the inspector callout. |

## Stage in the hero

- The six records are listed in `SPECIMENS` of `build_site.py`. Each is the first unit of the `record` view in the
  benchmark's own `prompts.jsonl`. The build parses the record, and the page shows its first 640 characters verbatim
  with the length of the whole prompt.
- Every drawing uses only numbers parsed from that record and is drawn in ink and grey. The NMR peak lists are
  sticks split by the reported coupling constants at the stated field strength; an unresolved range is a block whose
  area equals its integral for a 0.02 ppm line. The mass spectrum is the fragment list with relative intensity. The
  sequence is set in full with the substituted residue enlarged. The ECG is the clinical print layout of four columns
  of three leads on a 0.2 s by 0.5 mV grid. The expression values are the listed genes by rank.
- The skeletal formulas use 2D coordinates computed once with RDKit for the SMILES of that record
  (`make_specimen_mol_layout.py` writes `specimen_mol_layout.json`). The build uses the coordinates only when the
  stored SMILES equals the record, and the page falls back to the SMILES string otherwise.
- The result column reads the same tables as the rest of the page: entry, median and SOTA specialists, the three
  best of the frontier models in native units with 95% intervals, and the outcome of the best model on the six-level
  scale. A benchmark below the entry specialist on a dense record is labelled "Dense-signal wall". A line under the
  bars gives the channel control of that benchmark when `channel_controls.csv` has one.
- The record on the stage is ringed and named in the figure of all benchmarks below it.

## Motion

Motion marks a change of state. A new record fades in, sticks and bars grow from their baseline and traces draw from
left to right. The line on the selected tab fills over 7 s and the next record follows; it pauses while the pointer
or focus is on the stage, while the inspector is open and while the stage is out of view, and it stops for good once
a tab is chosen by click or key. The dashes of the connector move in the direction of the flow. All of it is off
under `prefers-reduced-motion`.

## Colour by meaning

- Plum means a language model beats a specialist. The three filled steps are the heatmap legend: beats SOTA with the
  95% CI (`--t3`), outperforms SOTA on the point estimate (`--t2`), outperforms the specialist median (`--t1`). A plum
  outline means the model matches SOTA within its interval. The hero figure, the leaderboard bars, the heatmap, the
  same-unit table and the catalogue outline all use this scale.
- Grey fill is the neutral scale: skill from 0 to 1 in heatmap cells, and benchmark counts in the catalogue.
- Rust, blue and sage identify the developer of a model and appear only on data marks. Marker shape separates the
  models of one developer.
- Ink squares mark a score that fell when the record was removed.

## Excused checker findings

`check_web_style.py` reports two review findings on `template.html`.

- `warm-paper`: the brief asks for a warm paper light mode by name (26 November 2026).
- `gradient-fill`: three gradients are scale keys and a state (the skill ramp in the heatmap legend, the count ramp
  in the catalogue legend, the diagonal hatch on `img n/a` cells). The others draw no fill: two are the 1 px lines
  of the hero grid, and the rest are masks that fade the grid at its edge and the record text at its last line.

The KPI strip is in the brief by name. It is set as a definition list on the ground with no tiles, and each figure
carries its denominator.

## Checks

- `python3 build_site.py` prints whether the per-model specialist tiers recomputed for the page equal
  `specialist_spectrum_summary.csv`.
- `review_2026-11-26/check_site.py walk` loads the built page in headless Chrome at 1440, 1280 and 390 px in light
  and dark, selects every tab by click and by key, opens the inspector from the stage for each record, clicks the
  knowledge-source rows and every filter combination, opens all 51 inspector views, and reports runtime errors and
  any element wider than the viewport. `check_site.py shots` rewrites the screenshots in that folder.
- Headless Chrome freezes CSS animations under `--virtual-time-budget`, so the screenshots are taken in real time
  with the load event held open by a local endpoint.
