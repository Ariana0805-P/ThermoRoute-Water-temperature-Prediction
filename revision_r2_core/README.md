# ThermoRoute: selected core code for the second revision

This directory publishes a small, working excerpt of the software accompanying
*Benchmark design and reported skill in short-lead river water-temperature
prediction: the role of seasonal damping*.

The selected original Python files are copied unchanged from the submission
source snapshot `ems-r2-v11`, commit
`d8695b3c81a176a037583f0cfc167f9fa025d765`. `PROVENANCE.json` records their
source paths and SHA-256 checksums. A GitHub commit containing this excerpt
has its own identifier; the full-archive commit is its provenance.

## Included code

| Path | Purpose |
| --- | --- |
| `src/thermoroute/thermoroute.py` | ThermoRoute model: learned relaxation proposal, variable–lag router, causal TCN, mixture of experts, point and quantile heads |
| `src/thermoroute/config.py` | Configuration types and constants required by the core modules |
| Other files in `src/thermoroute/` | Required local imports for feature construction, windowed tensors and provenance helpers |
| `examples/model_forward.py` | Synthetic forward pass with explicit station count, input dimensions, leads and correction limit |
| `examples/benchmark/cases.py` | Build a case registry and reference forecasts from user-supplied daily observations |
| `examples/benchmark/benchmark.py` | Common-case scoring, coverage accounting and optional regional resampling |
| `examples/benchmark/toy.csv`, `expected/`, `test_*.py` | Four-row example, expected outputs and the original benchmark tests |

The public excerpt contains no study panels, full case-level forecasts, trained
weights, result tables, Git bundle or full experiment orchestration. It is not
a complete reproduction package for the manuscript. The public release is
limited to the selected code and synthetic examples described here.

## Run the model interface example

Use Python 3.11 or newer in a virtual environment. The model example uses the
following third-party packages; the benchmark tools use only the Python standard
library.

| Package | Minimum version | Version used for local validation |
| --- | --- | --- |
| NumPy | 1.26 | 1.26.4 |
| pandas | 2.1 | 2.1.4 |
| PyTorch | 2.1 | 2.11.0 |

Install the dependencies directly, then run the model example from this directory:

```sh
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install "numpy>=1.26" "pandas>=2.1" "torch>=2.1"
python examples/model_forward.py
```

The example uses generated inputs and random, untrained weights. It verifies
the input/output interface, finite forecasts, quantile ordering, allocation
weights and the configured ±1 °C correction limit. Its predictions are not
scientific results. The quantile range itself is not constrained to that
correction interval.

Validated locally with Python 3.12, PyTorch 2.11.0, NumPy 1.26.4 and pandas
2.1.4. The synthetic model forward pass and all eight benchmark tests passed.

ThermoRoute combines a fixed damped-persistence anchor with a learned
correction. The learned thermal-relaxation proposal is distinct from the
frozen anchor. The correction limit is an algebraic model constraint; it is
not a bound on forecast error. In the original default configuration there
are three experts and leads of one, three and seven days.

The copied `config.py` also retains historical development settings. Those
values do not by themselves specify the complete second-revision experiment.
The example therefore explicitly supplies the dimensions and correction
scale it uses.

## Run the benchmark example

The scoring tools require only the Python standard library and can be used
without installing the model dependencies:

```sh
cd examples/benchmark
python benchmark.py
python -m unittest discover -p 'test_*.py' -v
```

The default command writes `comparison/summary.csv`, `coverage.csv` and
`stations.csv`. The checked-in `expected/` files provide the expected toy
results. To score external forecast columns on common cases, for example:

```sh
python benchmark.py --models candidate alternative --out comparison
python benchmark.py --second new_reference --out comparison
```

For real observations and forecasts supplied by the user:

```sh
python cases.py observations.csv --train 2006-01-01 2015-12-31 --evaluate 2021-01-01 2023-12-31 \
    --inputs air_temperature log_discharge --forecast model_A=model_A.csv --out cases.csv
python benchmark.py cases.csv --models model_A --first persistence --second damped \
    --regions region --draws 10000 --out my-results
```

`observations.csv` requires `site_id,date,temperature`; optional columns include
`region` and the input columns named by `--inputs`. A forecast file requires
`site_id,horizon,issue_date,target_date,prediction`. Keep station IDs as text,
dates in ISO format and temperatures in °C. Replace numeric missing-value
sentinels with blank fields before use. The tools treat such numbers as real
values. Run `python cases.py --help` and `python benchmark.py --help` for all
options.

## License

The selected original source files and scoring tools are provided under the
MIT license included here. Third-party libraries retain their own licenses.
The air2stream translation from the full submission archive is outside the
scope of this excerpt.
