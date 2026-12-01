# WHY: Construct and characterize a low-rank parameter correction without evaluating any network.
import numpy as np
Z=np.load("/work/source_weights.npz"); S=np.load("/work/boundary_weight_stats.npz"); R=np.load("/work/repair_design.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"][:,:,0,:]; B=Z["conv6_w"][:,:,:,0]
H=Z["fc1_w"]; F=Z["fc2_w"]; fb=Z["fc2_b"]; b=Z["conv5_b"]
pair=[7,9]; keep=[j for j in range(12) if j not in pair]; Fr=F-F[keep].mean(0)
r=R["dm"]; C=np.column_stack([r,b,np.ones(128)])
G6=np.einsum("ois,ojs->ij",B,B)
mask=np.zeros(12); mask[pair]=1
T=np.einsum("ho,oct->htc",H,B,optimize=True).reshape(128,-1)
GT=T@T.T; scale=np.trace(GT)/128
for priorridge in [.1,.3,1,3]:
    GP=G6+priorridge*np.trace(G6)/128*np.eye(128)
    invC=np.linalg.solve(GP,C)
    q=invC@np.linalg.solve(C.T@invC,np.array([1.,0.,0.]))
    P=np.eye(128)-np.outer(r,q)
    A0=np.einsum("op,pis->ois",P,A)
    print("prior ridge",priorridge,"constraints",q@C,"relative inferred conv5 edit",
          np.linalg.norm(A0-A)/np.linalg.norm(A),"right-factor quantiles",
          np.quantile(np.einsum("o,ois->is",q,A),[0,.1,.5,.9,1]))
    T0=np.einsum("ho,opt,pc->htc",H,B,P,optimize=True).reshape(128,-1)
    for ridge in [.01,.1,1]:
        delta=Fr@(T0-T)@T.T@np.linalg.inv(GT+ridge*scale*np.eye(128))
        nf=F.copy(); nb=fb.copy(); nf[pair]+=delta[pair]
        # P preserves conv5_b, so only the editable head's affine coefficient changes.
        nb[pair]-=delta[pair]@R["bias_coefficient"]
        np.savez(f"/work/projection_{priorridge:g}_{ridge:g}.npz",
                 mask=mask.astype(np.float64),fc2_w=nf.astype(np.float64),fc2_b=nb.astype(np.float64))
        print(" head ridge",ridge,"relative edit",np.linalg.norm(delta[pair],axis=1)/np.linalg.norm(F[pair],axis=1),
              "bias edit",nb[pair]-fb[pair])
