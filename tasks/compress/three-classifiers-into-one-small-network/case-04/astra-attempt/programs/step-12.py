# WHY: Transfer early-layer coefficients by least squares between weight-product tensors.
# The polynomial Gram matrices are computed from filter coefficients, not from network responses.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
s=open("/work/weight_compress_v2.py").read()
helper=r'''
def tensor_transfer(w,b,pw,pb,cin,length,input_center=None,size=32):
    n=w.shape[0];k=pw.shape[0]
    bc=b.copy();pc=pb.copy()
    if input_center is not None:
        bc+=boundary_sum(w,size)@input_center
        pc+=boundary_sum(pw,size)@input_center
    raw=np.c_[w.reshape(n,-1),bc]
    pro=np.c_[pw.reshape(k,-1),pc]
    C=block_diag(coefficient_metric(w,cin,length),[[.25]])
    L=metric_factor(C)
    V=raw@L;Q=pro@L
    norm=np.linalg.norm(V,axis=1)
    pn=np.linalg.norm(Q,axis=1)
    U=V/np.maximum(norm[:,None],1e-12)
    Q/=pn[:,None]
    cross=U@Q.T
    G=Q@Q.T
    # Frobenius objectives on tensor powers 0, 1, 2, and 4.
    kernel=lambda z:.5+z+.5*z*z+.25*z**4
    ridge=.01
    M=np.linalg.solve(kernel(G)+ridge*np.eye(k),
                      (norm[:,None]*kernel(cross)).T).T/pn[None,:]
    linear_error=np.linalg.norm(V-M@(pro@L))/np.linalg.norm(V)
    print("weight-tensor transfer linear residual",linear_error,
          "coefficient extrema",M.min(),M.max(),flush=True)
    return M

'''
s=s.replace("def early_layers(A,members,terms=2,seed=0):",helper+"\ndef early_layers(A,members,terms=2,seed=0):")
needle='''        for pos,j in enumerate(members):
            n=Ws[pos].shape[0]
            maps[j,k]=M[pos*n:(pos+1)*n]'''
replacement='''        if k<3:
            M=tensor_transfer(np.concatenate(Ws),np.concatenate(Bs),w,b,cin,lengths[k],
                              input_center=prev_t,size=32)
        for pos,j in enumerate(members):
            n=Ws[pos].shape[0]
            maps[j,k]=M[pos*n:(pos+1)*n]'''
assert needle in s
s=s.replace(needle,replacement,1)
open("/work/weight_compress_tensor.py","w").write(s)
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_compress_tensor import early_layers,finish_candidate
A=np.load("/work/source_weights.npz")
for tag,members in [("tensor_ens",[0,1,2]),("tensor_single2",[2])]:
    print("\nBUILD",tag,flush=True)
    out,maps,shared,cen,cin=early_layers(A,members,terms=2,seed=21)
    save=dict(out)
    save["cin"]=cin;save["members"]=np.array(members)
    for (j,k),v in maps.items():save[f"map_{j}_{k}"]=v
    for k,v in shared.items():save[f"shared_{k}"]=v
    for j,C in cen.items():
        for k,v in C.items():save[f"center_{j}_{k}"]=v
    np.savez(f"/work/early_{tag}.npz",**save)
    finish_candidate(A,save,tag)
