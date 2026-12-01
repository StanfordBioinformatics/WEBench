# WHY: Test weight quantization and row-space identities to identify how candidate edits were constructed.
import numpy as np
D=np.load("/work/heads.npz")
A,B,As,Bs,DA,DB=[D[k] for k in ["A","B","As","Bs","DAs","DBs"]]
np.set_printoptions(precision=6,suppress=True,linewidth=140)
def qstat(x):
    err=np.abs(x-x.astype(np.float32).astype(np.float64))
    ulp=np.abs(np.spacing(x.astype(np.float32))).astype(np.float64)
    return np.mean(err),np.median(err/np.maximum(ulp,1e-30)),np.mean(err < 1e-12),np.max(err)
print("Source quantization",qstat(A),qstat(B))
for j in range(10):
    print(j,"A quant",qstat(As[j]),"B quant",qstat(Bs[j]),
          "U2 quant",qstat(W[f"cand{j}_U2"]))
print("\nRound-number interpolation quantization, candidate2 fc2")
for alpha in [0.2,0.25,0.3,0.4,0.5,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.93,0.95,1.,1.05,1.1,1.15,1.2,1.25,1.3,1.4,1.5,1.6,1.8,2.,2.5,3.]:
    print(alpha,qstat(B+DB[2]/alpha))
print("\nDB row spaces relative to source B")
for j in range(10):
    L=np.linalg.lstsq(B.T,DB[j].T,rcond=None)[0].T
    print(j,"residual",np.linalg.norm(DB[j]-L@B),"nonbias row-constant fraction",
          np.linalg.norm(DB[j][:,:128].mean(1))*np.sqrt(128)/np.linalg.norm(DB[j][:,:128]))
print("\nCandidate0 weight edit within-group row differences")
for g in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]:
    for i in g[:-1]:
        r=DB[0][i]-DB[0][g[0]]
        print(i,g[0],"norm",np.linalg.norm(r),"nonbias constant residual",np.linalg.norm(r[:128]-r[:128].mean()),"bias",r[-1])
print("candidate9 fc2 weight row constant residual",np.linalg.norm(DB[9][:,:128]-DB[9][:,:128].mean(1,keepdims=True)))
