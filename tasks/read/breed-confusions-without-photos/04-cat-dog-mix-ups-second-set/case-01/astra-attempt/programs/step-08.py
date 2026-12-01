# WHY: Compare legal planted-cycle graphs with weight Gram matrices using a weight-only covariance model.
import numpy as np, itertools
from scipy.optimize import least_squares
dogs=[0,1,3,7]; cats=[2,4,5,6]
graphs={}
for ds in itertools.permutations(dogs):
    for cs in itertools.permutations(cats):
        p=np.empty(8,dtype=int)
        p[cats]=ds; p[dogs]=cs
        seen=set(); cycles=[]
        for j in range(8):
            if j not in seen:
                cyc=[]; q=j
                while q not in seen:
                    seen.add(q); cyc.append(q); q=int(p[q])
                cycles.append(cyc)
        if any(len(c) not in (2,4) for c in cycles): continue
        edges=tuple(sorted({tuple(sorted((j,int(p[j])))) for j in range(8)}))
        if edges not in graphs: graphs[edges]=(p,cycles)
H=np.eye(8)-np.ones((8,8))/8
v=H@W["fc2_w"]
mats={"fc2":v, "head":v@W["fc1_w"]}
allresults={}
for name,z in mats.items():
    G=z@z.T
    G/=np.trace(G)/8
    results=[]
    for edges,(p,cycles) in graphs.items():
        nc=len(cycles)
        def residual(theta):
            r=theta[:nc]; d=theta[nc:nc+8]; noise=theta[-1]
            M=np.eye(8)
            for ri,cyc in zip(r,cycles):
                for j in cyc: M[p[j],j]=ri
            pred=H@((M*d)@M.T+noise*np.eye(8))@H
            return (pred-G).ravel()
        x=np.r_[np.full(nc,.4),np.full(8,.7),.1]
        result=least_squares(residual,x,bounds=(np.zeros(nc+9),np.r_[np.full(nc,.95),np.full(8,5),2]),
                             max_nfev=90, ftol=1e-8,xtol=1e-8,gtol=1e-8)
        results.append((float(np.sum(result.fun**2)),cycles,result.x[:nc].tolist(),result.x[nc:nc+8].tolist()))
    results.sort(key=lambda x:x[0])
    allresults[name]=results
    print(name,"top cycle structures (squared Gram error, cycles, mixing ratios, latent diagonal):")
    for row in results[:10]: print(row)
np.save("/work/cycle_weight_fits.npy",allresults,allow_pickle=True)
print("Unique undirected graphs:",len(graphs))
