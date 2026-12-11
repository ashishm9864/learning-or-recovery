import sys, zlib, warnings; sys.path.insert(0,"/Users/ashish/comp. neuroscience"); warnings.simplefilter("ignore")
import numpy as np
from src import hier_check as C, hier as H
for ds in H.DATASETS:
    for w in ("spread","null"):
        r=1
        rng=np.random.default_rng([C.SEED,90,zlib.crc32(ds.encode()),C.WORLDS.index(w),r])
        th=C._draw(ds, C.ON if w=="null" else C.HYB, rng); data=C._setup(ds)[0]
        y,true=C.simulate(data,th,w,rng); st={**th,"G60":th.get("G60",.05),"s":th.get("s",.5)}
        s3=[C._to_z(ds,st),C._to_z(ds,C._generic(st)),C._to_z(ds,C._generic(st,1))]
        a=C.estimate(ds,y,s3,r)
        r2=np.random.default_rng(7); extra=[s3[0]+r2.normal(0,1.5,len(s3[0])) for _ in range(10)]+[C._to_z(ds,C._draw(ds,C.HYB,r2)) for _ in range(5)]
        b=C.estimate(ds,y,s3+extra,r)
        g=np.abs(np.asarray(C._setup(ds)[3](a["v"],y)[1])).max()
        nt=C.estimate(ds,y,s3[1:],r)
        print(ds,w,"3 starts nlp %.2f ms %.0f | 18 starts nlp %.2f ms %.0f | no-truth start nlp %.2f ms %.0f | grad %.1e mineig %.2f"%(a["nlp"],a["ms"][1],b["nlp"],b["ms"][1],nt["nlp"],nt["ms"][1],g,a["min_eig"]),flush=True)
