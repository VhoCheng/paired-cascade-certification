# Paired partial-cascade decision certification

Compact code-and-figure release accompanying **Certifying grid-hardening decisions under protection uncertainty using paired partial cascades**.

This repository focuses on three contributions:
1. Physical continuation bounds and residual-state cancellation on paired unfinished cascades.
2. Shared-threshold aggregation for fixed-action minimax-regret bounds.
3. Cost-aware global refresh and evidence-preserving caches.

![Framework](figures/01_framework.png)

## Contents

- `src/`: the core solver and its import dependencies, plus weighted same-forest certification.
- `run_demo.py`: runnable CPU example with explicit resource limits.
- `examples/`: one frozen IEEE57 configuration (JSON metadata + NPZ arrays).
- `figures/`: framework and six selected experimental figures.
- `results/`: compact aggregate tables for the factorial, weighted, independent-confirmation and repeated-run studies.
- `SOURCE_MANIFEST.json`: SHA256 hashes of the core source snapshot.

This is a deliberately compact release. It does not contain every experimental configuration, raw forest, historical source version or the complete paper. The selected static figures report the original study; running the small demo is an execution check, not a reproduction of all their numbers. The framework is a schematic illustration, not an exact IEEE network layout.

## Quick start

Use Python 3.10+ on Linux or macOS with a CPU. Install the dependencies in an environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py --output outputs/demo_budgeted
```

For the periodic comparator or individual information ablations:

```bash
python run_demo.py --method full --output outputs/demo_periodic
python run_demo.py --method no_cancel --output outputs/demo_no_cancel
python run_demo.py --method no_physics --output outputs/demo_no_physics
```

These short defaults use 64 DC solves/expansions and a 5-second soft search limit. Increase them explicitly, for example `--dc-cap 4096 --steps 1000000 --seconds 60`. Final certification and audit add time beyond the search allowance. Each invocation uses a fresh output directory. Run methods in separate processes: the implementation installs process-local solver caps. Numerical libraries use one thread per process.

The no-cancellation/no-physics demo modes change the search evidence and may change its trajectory. They are not the identical-forest factorial intervention used in the paper; that separate implementation is provided as `src/weighted_certificate.py` for use with retained in-memory forests.

## Code map

| Module | Purpose |
|---|---|
| `paired_frontier.py` | Joint relay-event partitions and partial paired states |
| `cost_scheduler.py` | Measured-cost global-refresh scheduling |
| `optimized_scheduler.py`, `priority_frontier.py` | Witness and area-priority expansion |
| `pair_atlas.py`, `fast_atlas.py`, `indexed_atlas.py` | Global shared-parameter certification |
| `loss_coalescing.py` | Equal-bound rectangle coalescing |
| `scale_model.py`, `phase1_reference.py`, `frozen.py` | DC cascade semantics and frozen model loading |
| `weighted_certificate.py` | Same-forest factorial and fixed-weight recertification |
| `run_optimized.py` | Solver orchestration and audit |

## Figures

1. Engineering framework: physical inputs, paired evidence, decision certificate and computation feedback.
2. Same-evidence physical-bound/cancellation factorial.
3. Shared versus separate-scenario upper bounds with three fixed weight profiles.
4. Fresh mandatory-action confirmation under time/solve budgets.
5. Computation-cost decomposition.
6. External sampled-minimax comparisons.
7. Execution-order repeatability control.

Time allowances are soft search budgets; reported total times include final certification. Repeated runs are not independent seeds. The results do not establish universal superiority over every comparator.

## Provenance

The source is extracted without algorithm changes from the completed experiment snapshots; the example is frozen benchmark-derived data. NumPy, SciPy and PYPOWER are external dependencies, not vendored here. The original benchmark uses MATPOWER/PYPOWER case conventions; preserve and consult their applicable notices and terms when reusing benchmark data.

The explanatory framework was prepared with OpenAI image_gen under manuscript-based direction and revised for scientific consistency. Its devices and intervals are schematic; it is a raster illustration. Exact formulas and assumptions are in the accompanying manuscript.

The repository URL, publication DOI and full public-reuse license have not been invented or assigned by this package. Add the chosen project metadata when publishing. The manuscript's public repository link will be inserted after the authors provide it.
