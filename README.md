# When does prediction pay? Code for the SUSCOM manuscript

Archived release v1.0.0 (main results): https://doi.org/10.5281/zenodo.25727944. Version 1.1.0 adds the test "Reacting at once"; the main results are unchanged.

Simulator (C, with the economic MPC solved by HiGHS), controllers (timeout, reactive, forecast rule, PABFD placement, MPC, SAC, SAC-MPC), tuning, test and analysis.

    pip install -r requirements.txt
    bash get_data.sh          # workload logs
    bash build.sh             # compiles src/sim.c (gcc)
    bash run_all.sh all       # about 6 h on two cores; without "all" it starts after tuning

`PROTOCOL.md` was written before any run on the test weeks; `results/protocol.sha256` is its hash and `results/best.json` the settings chosen on the tuning weeks before the test.

Job counts and load of the test weeks had been looked at before the protocol was fixed; no controller had been run on them. The protocol was not registered publicly beforehand.

| Paper item | Script | Data |
|---|---|---|
| Tables of logs, main results, paired differences, ratio, per log, forecasters | experiments/tables.py (prints LaTeX) | results/test.csv, best.json, forecasters.json |
| Thermal table and Fig. "Cost of thermal safety" | experiments/extra.py, analyse.py, figures.py | results/extra.csv, thermal.csv |
| Sensitivity table | experiments/extra.py, analyse.py | results/extra.csv, "secondary runs" in results/analysis.txt |
| Fig. ratio, energy-lateness curves, learning curves | experiments/figures.py | results/test.csv, log_sac*.json |
| Table "Reacting at once" (added after the main results were known) | experiments/event.py | results/event.csv, event_analysis.txt |
| All intervals, equal-lateness gaps, leave-one-out, score weights | experiments/analyse.py | results/analysis.txt, stats.csv |
| Check of the C simulator against the first Python version | check/ | check/regression.txt |

## Reproducing single results
`results/test.csv` holds every run on the test weeks, `results/tune.csv` every run on the tuning weeks. A single run: `episode('PIK', 50, 'mpc', (1, 10), 'lstm', wake=10)` from `src/run.py`.

All results are simulations; no hardware was used. The code was written and run with Claude (Anthropic); see the paper for how AI tools were used.

License: MIT (code). The workload logs belong to the Parallel Workloads Archive and its contributors.
