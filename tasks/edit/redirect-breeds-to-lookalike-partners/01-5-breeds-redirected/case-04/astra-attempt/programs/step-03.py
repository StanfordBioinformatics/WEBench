# WHY: Compute products of weight matrices to compare analytic pair-merge metrics; no inputs, outputs, or activations are used.
import numpy as np
z=np.load("/work/source_head.npz")
A,b,R,F,d=(z[k] for k in ["A","b","R","F","d"])
C=A-A.mean(axis=0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
F1=np.column_stack([F,d])
K=F1@F1.T
norm=np.sqrt(np.diag(K))
rho=np.clip(K/np.outer(norm,norm),-1,1)
# This is a deterministic arc-cosine kernel between fc1 weight directions.
Krelu=np.outer(norm,norm)/(2*np.pi)*(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)
for name,M in [("ordinary",np.eye(128)),("fc1 product",K),("fc1 directional kernel",Krelu)]:
    G=C@M@C.T
    cor=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    print("\nMETRIC",name)
    print("relative row norms:",np.sqrt(np.diag(G))/np.sqrt(np.mean(np.diag(G))))
    for s,t in R:
        gg=G[np.ix_([s,t],[s,t])]
        ab=np.linalg.solve(gg,np.diag(gg))
        print(f"{s}->{t}: cosine={cor[s,t]:.4f}, coefficients={ab}, common scale={np.trace(gg)/gg.sum():.4f}")
    print("correlations to pair sums (rows=all breeds, cols=pairs):")
    sums=np.column_stack([G[:,s]+G[:,t] for s,t in R])
    print(sums/np.sqrt(np.diag(G))[:,None]/np.array([np.sqrt(G[s,s]+G[t,t]+2*G[s,t]) for s,t in R])[None,:])
print("\ncorrelation of centered row sums with centered squared norms:",np.corrcoef(C.sum(axis=1),(C*C).sum(axis=1))[0,1])
print("head/fc1 directions singular spectra:",
      np.linalg.svd(C@F,compute_uv=False))
