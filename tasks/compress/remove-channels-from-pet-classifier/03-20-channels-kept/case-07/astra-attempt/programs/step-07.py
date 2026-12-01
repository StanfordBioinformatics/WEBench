# WHY: Derive shifted filter Gram matrices from weights and pooling geometry, without evaluating a network.
import numpy as np
Z=np.load("/work/analysis_weights.npz")
M=np.load("/work/weight_metrics.npz")
A=Z["A"].reshape(128,128,7)
K5=M["K5"]
n0=np.sqrt(np.sum(A*A,axis=(1,2)))
n5=np.sqrt(np.einsum("ict,cd,idt->i",A,K5,A,optimize=True))
Cs=[]; ws=[]; shifts=[]
for delta in range(-6,7):
    if delta>=0:
        L=A[:,:,:7-delta]; R=A[:,:,delta:]
    else:
        L=A[:,:,-delta:]; R=A[:,:,:7+delta]
    G0=np.einsum("ict,jct->ij",L,R,optimize=True)/np.outer(n0,n0)
    G5=np.einsum("ict,cd,jdt->ij",L,K5,R,optimize=True)/np.outer(n5,n5)
    Cs.append(.5*G0+.5*G5)
    ws.append((8-abs(delta))/64)
    shifts.append(delta)
Cs=np.array(Cs); ws=np.array(ws)
D=np.load("/work/tensor_design.npz")
print("Zero-shift Gram consistency:",np.max(np.abs(Cs[6]-D["C"])))
F=Z["F"]; sig=Z["sig"]; mu=Z["mu"]; Q=D["Q"]; B=F.T@Q@F
import sys
sys.path.insert(0,"/work")
from tensor_compression import coeff
aa,_=coeff(mu/sig,12); aa*=sig[None,:]
local=[]; pooled=[]
for p in range(1,13):
    Kloc=np.outer(aa[p-1],aa[p-1])*D["C"]**p
    Kpool=np.outer(aa[p-1],aa[p-1])*np.sum(ws[:,None,None]*Cs**p,axis=0)
    local.append(np.sum(B*Kloc))
    pooled.append(np.sum(B*Kpool))
print("Local tensor norms by degree:",np.round(local,4))
print("Pooled tensor norms by degree:",np.round(pooled,4))
print("Pooled/local total ratio:",sum(pooled)/sum(local))
np.savez("/work/pooling_metrics.npz",Cs=Cs,ws=ws,shifts=shifts,
         local=np.array(local),pooled=np.array(pooled))
# Preserve a valid preliminary answer, derived from the best weight-only factorization.
opt=np.load("/work/opt_pairs.npz")
R=opt["R"]; P=opt["P"]; t=opt["t"]
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
from scipy.special import ndtr
mc=phi+t*ndtr(t)
W=np.load("/work/source_weights.npz")
np.savez("/work/preliminary.npz",
         conv6_w=(R@(Z["A"]/sig[:,None])).reshape(20,128,7,1).astype(np.float64),
         conv6_b=(R@((Z["b"]-mu)/sig)+t).astype(np.float64),
         fc1_w=P.astype(np.float64),
         fc1_b=(W["fc1_b"]+F@Z["m"]-P@mc).astype(np.float64))
