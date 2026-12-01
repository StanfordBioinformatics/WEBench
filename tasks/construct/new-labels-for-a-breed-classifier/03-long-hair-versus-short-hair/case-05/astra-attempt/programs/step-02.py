# WHY: Compare weight-derived directions and spectra; no inputs, activations, or network outputs are used.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,b,F,f,s=[D[k] for k in ["A","b","F","f","s"]]
Ac=A-A.mean(axis=0)
U,t,Vt=np.linalg.svd(Ac,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("index | singular value | coat projection | fraction of coat contrast")
proj=U.T@s
for i in range(19):
    print(i, round(t[i],4), round(proj[i],4), round(proj[i]**2/20,4))
G=Ac@Ac.T
print("Row alignments with raw coat contrast:", s*(G@s))
print("Signed mean weight differences by row:", s*(Ac@np.ones(128)))
# Compare output-layer right singular vectors to fc1's left weight directions.
M=F@F.T
print("fc1 weight energy along fc2 right singular vectors:", np.diag(Vt@M@Vt.T))
print("fc1 row-space mean energy:", np.trace(M)/128)
print("fc2 column centered norms:", np.linalg.norm(Ac,axis=0))
print("fc2 column means:", A.mean(axis=0))
print("fc1 row sums:", F.sum(axis=1))
print("Correlations among fc2 column mean/norm, fc1 bias/row sum/norm:")
cols=np.array([A.mean(axis=0), np.linalg.norm(Ac,axis=0),f,F.sum(axis=1),np.linalg.norm(F,axis=1)])
print(np.corrcoef(cols))
print("Bias projection in fc2 left singular basis:", U.T@(b-b.mean()))
# Weight-only spectral constructions, reported as parameter vectors, not network evaluations.
for ridge in [0,0.1,0.25,0.5,1,2]:
    c=U[:,:19]@((U[:,:19].T@s)/(t[:19]**2+ridge))
    v=c@Ac
    v/=np.linalg.norm(v)
    print("ridge",ridge,"contrast row alignment:",np.round(s*(Ac@v),3),
          "bias",round(float(c@b/np.linalg.norm(c@Ac)),4),
          "coordinate sum",round(v.sum(),4))
