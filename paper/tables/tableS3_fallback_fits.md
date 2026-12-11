Table: The 3 hierarchical fits that used the pre-planned Laplace fallback. NUTS failed the convergence rule (max R-hat < 1.01 and min bulk ESS > 400) at the first run and again at the retry, so inference uses a Laplace approximation at the posterior mode. The last two columns compare the G60 estimate from the Laplace approximation with the one from the NUTS draws that failed the rule (exploratory; not used for inference).

| Data set | Model | N | First run: max R-hat, min ESS | Retry: max R-hat, min ESS | Worst-mixing parameters | G60 ms, Laplace: median [95% bound] | G60 ms, unconverged NUTS | LOO comparison |
|---|---|---|---|---|---|---|---|---|
| G&R 2024 | Hyb_RI2_R1 | 166 | 1.024, 117 | 1.063, 68 | log_tau_r, phi, log_rho | 54 [94] | 58 [80] | unreliable † |
| G&R 2022 | On_RI2_R1 | 157 | 1.029, 61 | 1.120, 17 | phi, log_tau_r, log_rho | online model (G60 = 0) | – | unreliable † |
| G&R 2022 | Hyb_RI2_R1 | 157 | 1.830, 3 | 1.011, 199 | log_tau_r, log_rho, phi | 84 [122] | 69 [80] | unreliable † |

ESS: effective sample size (bulk). In all fallback fits the worst-mixing parameters are the slow-fatigue terms of two-timescale RI, not G60. † In these data sets the LOO comparison is unreliable for other reasons as well (many participants with Pareto-k > 0.7). The Laplace and unconverged NUTS estimates differ by up to 15 ms in the median and 42 ms in the 95% bound, so the G60 estimates of these data sets carry extra approximation error. A later search from more starting points (exploratory) found better solutions for both hybrid fits: log posterior higher by 37 (G&R 2024) and 184 (G&R 2022), with gains of 42 and 62 ms. Neither the Laplace fits nor the NUTS runs in this table had reached them.
