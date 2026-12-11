import sys, warnings; sys.path.insert(0,"/Users/ashish/comp. neuroscience"); warnings.simplefilter("ignore")
import numpy as np
from src import hier_check as C, hier as H
from scipy.optimize import minimize
show=lambda t:{k:(np.round(float(np.exp(t[k])) if k.startswith("log") else t[k],4).tolist()) for k in ("G60","s","log_eta","log_a","log_tau_r","log_rho","phi","log_lam","mu","tau","m_sig","s_sig","rho_ar")}
for ds in ("gupta_rickard_2024","gupta_rickard_2022"):
    data,z0,_,vg,post=C._setup(ds); y=data["y"]
    def f(v):
        a,g=vg(v,y); a,g=float(a),np.asarray(g,float)
        return (a,g) if np.isfinite(a) and np.isfinite(g).all() else (1e10,np.zeros_like(v))
    def lap(v):
        k=len(v); h=1e-4; M=np.array([(f(v+h*np.eye(k)[j])[1]-f(v-h*np.eye(k)[j])[1])/(2*h) for j in range(k)]); w=np.linalg.eigvalsh((M+M.T)/2)
        return float(-f(v)[0]-0.5*np.log(np.maximum(w,1e-3)).sum()), w[0]
    la=H.load_fit(ds,"Hyb_RI2_R1","laplace"); nu=H.load_fit(ds,"Hyb_RI2_R1","retry"); n1=H.load_fit(ds,"Hyb_RI2_R1")
    fl=lambda o:{k:v.reshape((-1,)+v.shape[2:]) for k,v in o["post"].items()}
    P=fl(la); med={k:np.median(v,0) for k,v in P.items()}; med["L_corr"]=P["L_corr"][0]
    starts=[C._to_z(ds,{k:v[i] for k,v in P.items()}) for i in range(6)]
    for o in (nu,n1):
        Q=fl(o); n=len(Q["mu"]); starts+=[C._to_z(ds,{k:v[i] for k,v in Q.items()}) for i in np.linspace(0,n-1,8).astype(int)]
    starts+=C._starts(ds,{k:v[0] for k,v in P.items()},0)
    rng=np.random.default_rng(3); starts+=[z0+rng.normal(0,2,len(z0)) for _ in range(20)]
    fits=sorted([minimize(f,s,jac=True,method="L-BFGS-B",options=dict(maxiter=1500,maxfun=3000,maxcor=20)) for s in starts],key=lambda r:r.fun)
    print("=====",ds,"| stored Laplace loss",round(la["final_loss"],2),"max total ll laplace",la["ll"].sum(-1).max().round(1),"NUTS retry ll max/median",nu["ll"].sum(-1).max().round(1),np.median(nu["ll"].sum(-1),axis=1).round(1))
    for nm,o in (("NUTS first",n1),("NUTS retry",nu),("laplace",la)):
        d=H.derived(o); c=o["post"]["G60"].shape[0]; g=d["G60"].reshape(c,-1); m=d["G60_ms"].reshape(c,-1)
        print("  ",nm,"G60 per chain",[np.quantile(x,[.05,.5,.95]).round(3).tolist() for x in g],"ms",[np.quantile(x,[.05,.5,.95]).round(0).tolist() for x in m],"rhat",round(o.get("diag",{}).get("max_rhat",float("nan")),3))
    seen=[]
    for r in fits:
        if any(abs(r.fun-x)<.5 for x in seen): continue
        seen.append(r.fun)
        if len(seen)>7: break
        t={k:np.asarray(v)[0] for k,v in post(r.x[None]).items()}; ev,w0=lap(r.x)
        n=sum(abs(q.fun-r.fun)<.5 for q in fits); ms=t["G60"]*t["mu"][1]*(1-np.exp(t["log_eta"]))**9*1000
        print("  mode nlp %.2f (found %d/%d) log-evidence %.1f mineig %.2f ms %.0f"%(r.fun,n,len(fits),ev,w0,ms),show(t))
