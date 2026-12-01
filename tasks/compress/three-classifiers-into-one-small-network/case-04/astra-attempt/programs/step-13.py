# WHY: Map all source members into a fixed compact basis using only coefficient-tensor
# decompositions, preserving the strongest early-layer reconstruction found in weight diagnostics.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,numpy as np
from scipy.linalg import block_diag
from scipy.optimize import nnls
sys.path.insert(0,"/work")
from weight_compress_tensor import (centers,tensor_transfer,coefficient_metric,metric_factor,
                                   boundary_sum,coords,project_spatial,finish_candidate)
A=np.load("/work/source_weights.npz")
E0=np.load("/work/early_tensor_single2.npz")
E={k:E0[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b",
                            "shared_1","shared_2","shared_3"]}
E["members"]=np.array([0,1,2])
Cen={j:centers(A,j) for j in [0,1,2]}
for j in [0,1,2]:
    for k,t in Cen[j].items():E[f"center_{j}_{k}"]=t
cin=.8*np.ones((3,3))+.2*np.eye(3)
prev=None
for k in [1,2,3]:
    pw=E[f"c{k}_w"];pb=E[f"c{k}_b"]
    length={1:4.,2:1.5,3:1.}[k]
    pc=pb.copy()
    if prev is not None:pc+=boundary_sum(pw,32 if k==2 else 16)@prev
    metric=block_diag(coefficient_metric(pw,cin,length),[[.25]])
    L=metric_factor(metric)
    Q=np.c_[pw.reshape(len(pw),-1),pc]@L
    for j in [0,1,2]:
        w=A[f"m{j}_conv{k}_w"].copy();b=A[f"m{j}_conv{k}_b"].copy()
        if k==1:w=np.pad(w,((0,0),(0,0),(1,1),(0,0)))
        else:
            size=32 if k==2 else 16
            oldoffset=boundary_sum(w,size,1 if k==2 else 2)@Cen[j][k-1]
            w=np.einsum("oihw,ir->orhw",w,E[f"map_{j}_{k-1}"])
            old=coords(*w.shape[-2:],dy=1 if k==2 else 2,dx=1 if k==2 else 2)
            w=project_spatial(w,old,(3,3),length=length)
            b+=oldoffset-boundary_sum(w,size)@prev
        print("anchor member/layer",j,k,flush=True)
        M=tensor_transfer(w,b,pw,pb,cin,length,prev,32 if k<3 else 16)
        if k==3:
            bc=b+boundary_sum(w,16)@prev
            V=np.c_[w.reshape(len(w),-1),bc]@L
            cos=(V@Q.T)/(np.linalg.norm(V,axis=1)[:,None]*np.linalg.norm(Q,axis=1)[None,:])
            positive=np.zeros_like(M)
            for i in range(len(w)):
                ids=np.argsort(cos[i])[-2:]
                positive[i,ids]=nnls(Q[ids].T,V[i])[0]
            # Conservative blend around the max-pooling interface.
            M=.5*M+.5*positive
        E[f"map_{j}_{k}"]=M
    gram=Q@Q.T
    gram/=np.sqrt(np.diag(gram)[:,None]*np.diag(gram)[None,:])
    t=E[f"shared_{k}"]
    cin=2*(.35*np.eye(len(t))+.5*gram+.15*gram**2)*t[:,None]*t[None,:]
    prev=t
E["cin"]=cin
np.savez("/work/early_anchor.npz",**E)
finish_candidate(A,E,"anchor")
