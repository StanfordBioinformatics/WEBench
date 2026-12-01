# WHY: Factor output-weighted quadratic parameter tensors into the existing final-layer
# dictionary, and preserve the affine linear component algebraically.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,numpy as np
from scipy.linalg import block_diag
sys.path.insert(0,"/work")
from weight_compress_paired import coefficient_metric,metric_factor,boundary_sum

def quadratic_head(tag,earlytag):
    A=np.load(f"/work/candidate_{tag}.npz")
    E=np.load(f"/work/early_{earlytag}.npz")
    T=np.load(f"/work/tail_{tag}.npz")
    w,b,h=T["w"],T["b"],T["h"]
    center=E["shared_3"]
    pw=A["c4_w"][:46].copy()
    pb=A["c4_b"][:46].copy()
    C=block_diag(coefficient_metric(pw,E["cin"],1.),[[.25]])
    L=metric_factor(C)
    raw=np.c_[w.reshape(len(w),-1),b+boundary_sum(w,8)@center]
    prot=np.c_[pw.reshape(46,-1),pb+boundary_sum(pw,8)@center]
    V=raw@L
    Q=prot@L
    norms=np.linalg.norm(V,axis=1)
    U=V/np.maximum(norms[:,None],1e-12)
    pn=np.linalg.norm(Q,axis=1)
    Q/=pn[:,None]
    pw/=pn[:,None,None,None]
    pb/=pn
    H=h*norms[None,:]
    B0=A["fc_w"][:,:46]*pn[None,:]
    G=Q@Q.T
    cross=U@Q.T
    radial=H.sum(1)
    # Match sum_i H_ci U_i U_i^T and its trace, with a coefficient-space ridge.
    trace_weight=.5
    ridge=.02
    K=G**2+trace_weight*np.ones((46,46))+ridge*np.eye(46)
    rhs=H@(cross**2)+trace_weight*radial[:,None]+ridge*B0
    B=np.linalg.solve(K,rhs.T).T
    B-=B.mean(0,keepdims=True)
    gram_source=U@U.T
    constant=np.sum((H.T@H)*(gram_source**2))
    def losses(B):
        second=constant+np.sum((B.T@B)*(G**2))-2*np.sum(B*(H@(cross**2)))
        trace=np.sum((B.sum(1)-radial)**2)
        return np.sqrt(max(0,second)/max(constant,1e-30)),np.sqrt(trace)
    print(tag,"quadratic weight-tensor errors old/new",losses(B0),losses(B),
          "coefficient change",np.linalg.norm(B-B0),flush=True)
    linear=T["linear"] if "linear" in T.files else np.zeros((10,48*9))
    base=T["base"] if "base" in T.files else T["hb"]
    correction=linear+.5*(h@w.reshape(len(w),-1)-B@pw.reshape(46,-1))
    fb=base+.5*(h@b-B@pb)
    u,s,vt=np.linalg.svd(correction,full_matrices=False)
    lv=vt[:9]*np.sqrt(s[:9,None])
    lu=u[:,:9]*np.sqrt(s[:9])[None,:]
    out={k:A[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
    out["c4_w"]=np.r_[pw,lv.reshape(9,48,3,3),-lv.reshape(9,48,3,3)]
    out["c4_b"]=np.r_[pb,np.zeros(18)]
    out["fc_w"]=np.c_[B,lu,-lu]
    out["fc_b"]=fb
    out={k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
    np.savez(f"/work/candidate_quadratic_{tag}.npz",**out)
    original=linear+.5*h@w.reshape(len(w),-1)
    reduced=.5*out["fc_w"]@out["c4_w"].reshape(64,-1)
    print("linear identity residual",np.linalg.norm(original-reduced)/np.linalg.norm(original),
          "max absolute parameter",max(np.max(np.abs(v)) for v in out.values()),flush=True)

for tag,early in [("v2_ens","v2_ens"),("v2_single2","v2_single2"),
                  ("expanded_ens","v2_ens"),("expanded_single2","v2_single2")]:
    quadratic_head(tag,early)
