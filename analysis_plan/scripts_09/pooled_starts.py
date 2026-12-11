"""Is the observed LR of the calibrated tests (src.bootstrap4) stable when both models get many starts?"""
import sys, warnings, json, time; sys.path.insert(0, "."); warnings.simplefilter("ignore")
from concurrent.futures import ProcessPoolExecutor
def job(ds):
    from src import bootstrap4 as B, models as M
    ob = B.observed(ds)["RI2"]; S = B.real_series(ds); t0 = time.time()
    on, hyb = (B._gm(m) for m in B.PAIRS["RI2"])
    a = M.gfit(on, S, "time", n_starts=40, seed=77, seeds=[ob["theta"]], n_screen=300)
    b = M.gfit(hyb, S, "time", n_starts=40, seed=78, seeds=[ob["hyb_theta"], {**a.theta, "G60": 0.01, "s": 0.5}], n_screen=300)
    return dict(dataset=ds, lr_paper=ob["lr"], lr_many=2 * (a.nll - b.nll), on_gain=ob["nll_on"] - a.nll, hyb_gain=ob["nll_hyb"] - b.nll,
                G60_paper=ob["G60"], G60_many=b.theta["G60"], secs=round(time.time() - t0))
if __name__ == "__main__":
    from src.bootstrap4 import DATASETS
    out = []
    with ProcessPoolExecutor(5) as ex:
        for r in ex.map(job, DATASETS):
            out.append(r); print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    json.dump(out, open("results/pooled_starts_check.json", "w"), indent=1)
