# WHY: Compare scale-invariant per-neuron path weights and neuron-direction alignment to candidate 6.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
base=np.load("/work/base_heads.npz")
H=[dict(np.load(f"/work/head{j}.npz")) for j in range(10)]
HH=[dict(A=base["A"],B=base["B"])]+H
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
for subset in [list(range(12))]+groups:
    paths=[]
    for h in HH:
        Bout=h["B"][subset,:-1]
        Bout=Bout-Bout.mean(axis=0,keepdims=True)
        paths.append(Bout[:,:,None]*h["A"][None,:,:])
    X=np.array([t.ravel() for t in paths])
    ref=X[7]
    norm=np.linalg.norm(X,axis=1)
    print("\nsubset",subset)
    print("norm",norm)
    print("cos6",(X@ref)/(norm*np.linalg.norm(ref)))
    print("dist6",np.linalg.norm(X-ref,axis=1))
    source=X[0]; dref=ref-source
    changes=X-source
    print("projection along source-to6",changes@dref/(dref@dref))
for j,h in enumerate(H):
    dots=np.sum(h["A"]*H[6]["A"],axis=1)
    ns=np.linalg.norm(h["A"],axis=1)*np.linalg.norm(H[6]["A"],axis=1)
    print(j,"neuron direction cos quantiles",np.quantile(dots/ns,[0,.1,.5,.9,1]))
