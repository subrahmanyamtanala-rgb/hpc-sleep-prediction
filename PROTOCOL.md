# Protocol, frozen before any run on the test weeks
## Data
- Confirmatory logs and test weeks, never simulated or inspected in earlier versions of the study: BLUE, HPC2N, SDSC SP2, PIK weeks 48-59; ANL Intrepid (new log) weeks 22-33. 12 weeks per log, 60 trace-weeks.
- CTC SP2 has no unseen weeks (48 weeks long). Weeks 36-47 were seen before; it is reported apart and is in no pooled result.
- Tuning weeks: 24-35 (ANL 12-21). Forecaster training weeks 4-23, early stopping 24-27 (ANL 2-11 and 12-14).
- ANL Intrepid: one VM stands for 64 cores (smallest allocation 256 cores).
## Changes from the previous version
- Jobs running or queued in the log when a simulated period starts are included.
- "True arrivals" uses requested, not true, runtimes for jobs that have yet to arrive.
- The MPC uses the idle power of the simulated hosts also in the half-idle-power test.
- 12 tuning weeks instead of 4.
## Design
- Wake-up time W = 3, 10, 20 min; grace period G = 5, 10, 20, 30 min. A job is late if it waits longer than max(G, 0.5 runtime). G = 10 is the reference.
- Score J = 100 E/E_always + 2 L. Every parameter is chosen per log, W and G by the mean J over the tuning weeks.
- Grids: reactive reserve {0,.0125,.025,.0375,.05,.075,.1,.125,.15,.2,.25,.3}; timeout {5,15,30,60,120,240,480} min; MPC rho {0,.25,.5,1,1.5,2,3} x mu {1,3,10,30} for each information level (LSTM, none, true arrivals, perfect); forecast rule with the reserve grid (LSTM, true arrivals); PABFD threshold {.7,.8,.9,1}.
- SAC and SAC-MPC at W = 10, G = 10: 69 120 steps, 3 seeds per log, best of 30 checkpoints on six tuning weeks.
## Hypotheses (tested on the 60 fresh trace-weeks)
- H1: perfect information lowers J relative to the reactive rule at G = 10 for W = 10 and 20.
- H2: the gain from perfect information is larger in the five (W,G) pairs with W >= G than in the seven pairs with W < G.
- H3: the MPC with the LSTM uses less energy than the reactive rule at equal lateness (W = 10 and 20, G = 10).
- H4: the MPC with the LSTM uses less energy at equal lateness than the MPC without a forecast.
- H5: J of the MPC with the LSTM against the reactive rule at tuned settings, G = 10 (two-sided, no expected sign).
## Statistics
- Unit of replication: the log (5). Main interval: mean of the five log means +/- t(0.975, 4 df) x standard error. Secondary: two-level bootstrap (logs, then weeks), 10 000 draws. Number of logs with the same sign.
- Equal lateness: per log, mean energy gap over the range of lateness covered by both curves (settings swept at mu = 3; least energy at or below each lateness level), then as above.
- All other analyses (thermal stress, capacity, idle power, queue order, sleep transition, score weight, single settings) are secondary.
