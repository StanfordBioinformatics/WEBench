# WHY: Globally maximize the ten nearly concave preactivations by an exact finite LP decomposition.
import numpy as np, scipy.optimize as so, scipy.sparse as sp, itertools, time
D=np.load("/work/source_weights.npz"); T=np.load("/work/relax_data.npz")
G=T["G"]; Q=T["Q"]; F=T["F"]; lo=D["lo"]; hi=D["hi"]
special=np.flatnonzero(np.sum(Q>0,axis=1)<25)
results={}; start=time.time()
for j in special:
    pos=np.flatnonzero(Q[j]>0); neg=np.flatnonzero(Q[j]<0)
    AA=sp.hstack([sp.csr_matrix(G[neg,:12]),-sp.eye(len(neg))],format="csr")
    bb=-G[neg,-1]
    bounds=list(zip(lo,hi))+[(0,None)]*len(neg)
    vals=[]; records=[]
    for bits in itertools.product([0,1],repeat=len(pos)):
        ff=F[j]+(Q[j,pos]*np.array(bits))@G[pos]
        c=np.r_[-ff[:12],-Q[j,neg]]
        r=so.linprog(c,A_ub=AA,b_ub=bb,bounds=bounds,method="highs")
        assert r.success
        val=-r.fun+ff[-1]
        vals.append(val)
        records.append((bits,val))
    results[int(j)]=max(vals)
    print("row",j,"positive hinges",pos.tolist(),"exact LP-decomposition maximum",max(vals),"best branch",records[int(np.argmax(vals))][0])
np.savez("/work/special_max.npz",indices=np.array(list(results)),maxima=np.array(list(results.values())))
print("elapsed",time.time()-start)
# Compare effective second-layer forms after output weighting, searching algebraic near-pairs.
E=np.c_[Q,F]*D["W3"][0,:,None]
pairs=[]
for j in range(768):
    if D["W3"][0,j]<=0: continue
    candidates=np.flatnonzero(D["W3"][0]<0)
    counts=np.count_nonzero(E[candidates]+E[j],axis=1)
    for k,cnt in zip(candidates[counts<30],counts[counts<30]):
        pairs.append((j,int(k),int(cnt)))
print("weighted preactivation near-cancel pairs (<30 unequal coefficients)",pairs)
np.savez("/work/second_nearpairs.npz",pairs=np.array(pairs,dtype=int).reshape(-1,3))
