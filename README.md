# Multifrequency B-mode detection under foreground covariance bounds

Cheng-Yen Lin · Software and derived data · Version 1.0.0

This release computes worst-case detection power from multifrequency BB auto-
and cross-spectra. It includes the five instrument scenarios, forecast inputs,
simulation summaries, interval enclosures, numerical checks and plotting code.
It contains no new sky observations. The results depend on the covariance
ceiling assumed under the null hypothesis.

## A first calculation

Use CPython 3.12. Run from the root of a checkout or extracted archive.
The commands below use a POSIX shell. Choose fresh output directories
outside the checkout. The first command needs only the standard library.

~~~sh
python3.12 reproduce.py
python3.12 -m venv ../bmode-numerical
py=../bmode-numerical/bin/python
"$py" -m pip install -r requirements.txt
"$py" -m pip check
"$py" reproduce.py reference --out ../bmode-reference
~~~

The reference run reconstructs the effective-mode forecasts directly from
the five survey descriptions, 47 channel rows, regional foreground powers
and tensor and lensing templates. It solves a generalized eigenvalue
problem and integrates a characteristic function. It also checks two small
examples (Gaussian powers and covariance geometry). A separate check covers
strict overlap, the boundary, mixed bins and singular noise. No archived numerical
result is staged in the calculation directory.

Inspect `../bmode-reference/work/results/paper_i_reference.json`. For
`litebird2022` the tensor amplitude for 95% power at a pointwise 5%
false-alarm rate rounds to 0.000775 in the absence of a null foreground and
0.00628 with the baseline ceiling. This is a conditional sensitivity
calculation. A 95% upper confidence limit answers a different question.

## Reproduction options

~~~sh
"$py" reproduce.py render  --out ../bmode-render
"$py" reproduce.py numeric --out ../bmode-numeric --workers 4
~~~

| Run | Fresh calculations | Previously computed inputs used |
|---|---|---|
| `reference` | Direct forecasts, geometry and small-model tests | None of the 21 result files |
| `render` | Six numerical tables, four figures, data series and a Monte Carlo check of the projected test | All 21 result files |
| `numeric` | CAMB check, forecasts, interval bounds, fixed-pattern tests, scans, allocations, calibration and all rendering | Seven map summaries |
| `full` | All of `numeric` plus the map simulations and the complex-storage comparison | None of the 21 result files |

The numerical table fragments are in `work/export/tables/` and the figure
files in `work/export/figures/`. In the table fragments `\rs` denotes
`r_{95}`. The function names `path7_*` refer to the Gaussian covariance
calculation and its validation utilities. The code in `outputs/` reads
numerical records and writes tabular and graphical results.

Each run writes the commands, return codes, reused inputs, durations and
output hashes to `run.json` under the specified directory. Check the
individual logs if any command fails. `expected.json` lists the 21
numerical JSON outputs, 13 CSV tables, six TeX table bodies and four
PDF plots. Intermediate files and EPS copies are excluded. Add `--strict`
to require equality of the listed recomputed files down to the byte.
Numerical libraries, fonts, architecture and solver versions can change
roundoff, layout or random-number results. A mismatch warrants checking
the affected values. A byte match only confirms reproduction of this
calculation. The reference environment used Python 3.12.14 on macOS arm64.

### Optional simulation of cut skies

Use a separate interpreter. The harmonic transforms and the main
calculations use different NumPy and SciPy versions. The initial
download is about 7.33 GB, in addition to scratch space for the maps.
PySM uses its normal local data search and Astropy cache. To use local
templates set `PYSM_LOCAL_DATA` to a directory with the hierarchy shown in
[evidence/pysm-templates.csv](evidence/pysm-templates.csv). The 44 files
are supplied by their original provider. The map pipeline checks their
lengths and SHA-256 hashes.

~~~sh
python3.12 -m venv ../bmode-maps
maps=../bmode-maps/bin/python
"$maps" -m pip install -r requirements-prd-maps.txt
"$maps" -m pip check
"$py" reproduce.py full --maps-python "$maps" --out ../bmode-full --workers 8
~~~

The simulation forms scalar B maps, applies a mask and uses the
corresponding window functions. It omits E-to-B leakage. Within a
configuration, forcing different foreground patterns through the same
CMB and noise draws gives dependent counts. Each row in the sky-rate
table describes a separate test. A per-row binomial interval does not
control the probability of any false alarm over many tests.

## What the numbers mean

For each multipole bin, the null foreground is positive semidefinite and
bounded above by a specified covariance matrix in the Loewner order.
Under the signal hypothesis any positive semidefinite foreground is
allowed. Noise, residual lensing and channel responses are specified.
For independent real Gaussian modes one can compress each informative
bin to a single power. Integer mode counts define that experiment.
Noninteger effective counts define a Gamma approximation to the masked
sky. The simulations test where that approximation or the foreground
assumptions fail. They cannot establish a bound for the actual sky.

The survey labels are LB22 (LiteBIRD 2022), LB26 (illustrative LiteBIRD
2026), SO-G and SO-B (two Simons Observatory cases) and S4 (CMB-S4 SAT
reference). Band centers are in GHz, beam FWHM in arcminutes, map depths
in microkelvin arcminutes and powers in thermodynamic microkelvin squared.
The foreground input tables use D-ell and the projected spectra use C-ell.
The amplitude and all probabilities are dimensionless.

| [CSV files](export/evidence/) | Reading the records |
|---|---|
| `brackets`, `power` | Bounds on targets and the power curves. Null upper and signal lower tails bracket their prescribed probabilities. |
| `weights`, `projection-check` | Apply each row's frequency weights to the matrix of spectra in that bin. Multiply the projected power by the score coefficient and sum over bins for the specified design and bound. Compare to its critical value. The check uses 400,000 draws per side and setting. |
| `illustration` | Analytic example used in the schematic. A plotted range need not contain the entire tail. |
| `symmetric`, `cleaning` | Additional bounds with a ceiling on each side and the effect of adding spectral constraints to fixed linear weights. |
| `sky-rates` | Use `planned` for the main stress test (2,000 draws per case). The `fitted` and `centre` runs use information from noise-free foregrounds. |
| `sky-projection`, `mask-profiles` | Matrix- and direction-specific diagnostics. Compare a projected power to the bound in the same direction. This ratio is not a probability. |
| `scan` | Rejection counts over fixed targets and searches. A single-target test has a different size guarantee from a search. |
| `allocation` | Divide the integer entries by `total_units` for candidate inverse-noise fractions. The multi-bin designs have feasibility checks and a relaxation bound. |
| `response` | Sufficient detection targets for hard response bounds. See `paper_i_calibration.json` for the distinct random-error experiment. |

The 21 files in [results/](results/) record parameters, enclosures and
aggregated draws. The analysis scripts preserve seeds. The two interval
summaries include the hashes of the exact input subsets distributed here.
Ball arithmetic verifies signs and inequalities for the specified numerical
models. It does not certify a true Galactic covariance or the simulation
model. In particular some fixed skies exceed the postulated foreground
bounds and lead to frequent false alarms.

## Inputs and attribution

Instrument inputs and reading notes are in [data/instruments/](data/instruments/).
They use [LiteBIRD 2022](https://arxiv.org/abs/2202.02773), the
[2026 concept](https://arxiv.org/abs/2607.25285), [SO](https://arxiv.org/abs/2302.04276)
and [S4](https://arxiv.org/abs/2502.04300). The LB26 depths were read from
a figure. The beam values are from [Montier, slide 8](https://indico.in2p3.fr/event/36914/contributions/162794/attachments/96993/149150/LiteBIRD_Status_CMB-France_Oct25.pdf).
To check all 12 LB26 depths, run `"$py" scripts/read_litebird2026.py`.
This optional command downloads the source archive from arXiv, checks the
figure hash and compares the digitized bars with the frequency table.
The combined depth is 2.476 microkelvin arcminutes. The foreground reference
powers use [Planck XI, Table C.3](https://arxiv.org/abs/1801.04945),
the cited SO study and [BK18](https://arxiv.org/abs/2110.00483). The
[foreground inputs](data/foregrounds/) retain only the required numbers.
The [two derived CAMB spectra](data/derived/) have a scale-invariant
tensor input. Their headers give the settings, and
`verify/paper_i_templates.py` regenerates and compares them.

The calculations use [CAMB](https://camb.info/),
[HEALPix](https://doi.org/10.1086/427976),
[healpy](https://doi.org/10.21105/joss.01298),
[PySM 3](https://doi.org/10.21105/joss.03783) and
[Arb via python-flint](https://python-flint.readthedocs.io/).
Sky templates and dependency distributions are obtained separately and
retain their original terms. AI tools contributed to the code, numerical
analysis, checks, plots and documentation. See [CITATION.cff](CITATION.cff)
for the software and data citation.
