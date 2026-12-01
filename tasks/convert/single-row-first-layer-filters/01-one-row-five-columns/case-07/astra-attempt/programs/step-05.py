# WHY: Derive DC-preserving kernel projections in fixed spatial metrics and inspect weight-space losses only.
import numpy as np
w=np.asarray(W["conv1_w"])
coords=np.array([(y,x) for y in range(3) for x in range(5)])
d=np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
J=np.arange(5,10)
color=.9*np.ones((3,3))+.1*np.eye(3)
a=w.reshape(32,45)
m=np.load("/work/metric_analysis.npz")

metrics={
    "exponential_6": np.exp(-d/6),
    "exponential_3": np.exp(-d/3),
    "blurred_multiscale": sum(
        c*np.exp(-d*d/(2*s*s))
        for c,s in zip(m["coef"][:7],m["scales"]) if c>0 and np.isfinite(s))
}
for name,C in metrics.items():
    V=C[np.ix_(J,J)]
    H=np.linalg.solve(V,C[:,J].T).T
    v=np.linalg.solve(V,np.ones(5))
    H+=(1-H.sum(axis=1))[:,None]*v[None,:]/v.sum()
    k=np.einsum("ocp,pq->ocq",w.reshape(32,3,15),H)
    full=np.einsum("oi,ij,oj->o",a,np.kron(color,C),a)
    thin=k.reshape(32,15)
    reduced=np.einsum("oi,ij,oj->o",thin,np.kron(color,V),thin)
    cross=np.einsum("oi,ij,oj->o",a,np.kron(color,C[:,J]),thin)
    print(name)
    print("Outer-row projection matrix:",np.round(H[:5],3))
    print("Filter norm ratios:",np.round(np.sqrt(reduced/full),3))
    print("Kernel metric cosines:",np.round(cross/np.sqrt(full*reduced),3))
    print("Maximum RGB DC difference:",np.max(np.abs(k.sum(axis=2)-w.sum(axis=(2,3)))))
    np.savez("/work/projection_"+name+".npz",kernel=k,full_norm_sq=full,
             reduced_norm_sq=reduced,cross=cross,H=H,C=C)
