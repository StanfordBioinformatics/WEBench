# WHY: Write the final low-rank repair using only weight-derived corrections.
# No images, activations, logits, or behavioral fitting are used.
import numpy as np
from scipy.optimize import minimize, minimize_scalar

np.set_printoptions(precision=7,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
K=np.array([1,2,6,7])
Rc=np.array([0,5,8]); Rd=np.array([4,9,11]); R=np.r_[Rc,Rd]
T=np.array([3,10]); targets=np.array([3,3,3,10,10,10])
I=np.eye(128)

def structural_projector(AA):
    # Ridge complexity is calibrated solely by prediction of supplied
    # unaffected output-weight entries from incoming weight rows.
    X=AA-AA.mean(0)
    u,s,_=np.linalg.svd(X,full_matrices=False)
    def objective(loglam):
        lam=np.exp(loglam)
        P=(u*(s*s/(s*s+lam)))@u.T
        H=P+np.ones((128,128))/128
        E=(B[K]-B[K]@H)/(1-np.diag(H))[None,:]
        return np.mean(E*E)
    fit=minimize_scalar(objective,bounds=(np.log(.2),np.log(3.2)),method="bounded",
                        options={"xatol":1e-10})
    lam=float(np.exp(fit.x))
    P=(u*(s*s/(s*s+lam)))@u.T
    return P,lam,float(np.sqrt(fit.fun))

P,lam0,loo0=structural_projector(A)
dr=(B[K].mean(0)-B[R].mean(0))@(I-P)
dt=(B[K].mean(0)-B[T].mean(0))@(I-P)
Br=B.copy()
Br[R]+=dr
Br[T]+=dt
Bc=Br-Br.mean(0)

# First-layer inverse-transfer directions. Their span has dimension at most six.
L=(Bc[targets]-Bc[R]).T
Lg=np.column_stack([L[:,:3].sum(1),L[:,3:].sum(1)])
Xg=np.column_stack([Lg,np.ones(128)])
tw=np.linalg.lstsq(Xg,A.mean(1),rcond=None)[0][:2]
tb=np.linalg.lstsq(Xg,a,rcond=None)[0][:2]
Gcorr=np.column_stack([np.repeat(tw[:,None],128,axis=1),tb])
F=np.column_stack([A,a])
Fm=F-Lg@Gcorr
Dclasses=np.stack([np.outer(L[:,i],Bc[R[i]]@Fm[:,:128]) for i in range(6)])
mask=~np.eye(128,dtype=bool)
qfits=[]
for CC in [C/np.linalg.norm(C,axis=1)[:,None],C,C-C.mean(0)]:
    GG=CC@CC.T
    def gram_objective(q):
        AA=Fm[:,:128]-np.einsum("i,ijk->jk",q,Dclasses)
        H=AA.T@AA
        scale=np.dot(H[mask],GG[mask])/np.dot(GG[mask],GG[mask])
        return np.linalg.norm((H-scale*GG)[mask])
    fit=minimize(gram_objective,np.full(6,.05),bounds=[(0,.4)]*6,
                 method="L-BFGS-B",
                 options={"ftol":1e-13,"gtol":1e-8,"maxiter":1000})
    qfits.append(fit.x)
qfits=np.array(qfits)
# Shrink the structural estimate because filter-Gram alignment is only a proxy.
q=.75*np.median(qfits,axis=0)
Fnew=Fm-L@np.diag(q)@Bc[R]@Fm
Pnew,lam1,loo1=structural_projector(Fnew[:,:128])

# Limit class-specific residual outliers, calibrated from unaffected weights.
base=Br[K].mean(0)@(I-Pnew)
pred=Br@Pnew+base[None,:]
pred+=(Br.mean(1)-pred.mean(1))[:,None]
E=Br-pred
EK=B[K]-B[K]@Pnew
EK-=EK.mean(1,keepdims=True)
EK-=EK.mean(0,keepdims=True)
sigma=float(np.sqrt(np.mean(EK*EK)/(1-1/len(K))))
Bclean=Br.copy()
Bclean[R]=pred[R]+np.clip(E[R],-2.5*sigma,2.5*sigma)

# Conservative signal-only restoration, informed by the earlier weight-Gram
# comparisons; arbitrary residual components are not amplified.
Sig=(Bclean-Bclean.mean(0))@Pnew
Bnew=Bclean.copy()
Bnew[Rc]+=.50*Sig[Rc]
Bnew[Rd]+=.45*Sig[Rd]
Bnew[3]-=.125*Sig[Rc].sum(0)
Bnew[10]-=.35*Sig[Rd].sum(0)
bnew=b.copy()
bnew[R]+=b[K].mean()-b[R].mean()
bnew[T]+=b[K].mean()-b[T].mean()

# Factor the affine first-layer edit into the required 12-column form.
delta1=Fnew-F
u,s,vh=np.linalg.svd(delta1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
rank=int(np.sum(s>1e-10))
assert rank<=12
U1[:,:rank]=u[:,:rank]*np.sqrt(s[:rank])
V1[:rank]=np.sqrt(s[:rank])[:,None]*vh[:rank]
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Bnew-B,bnew-b]).astype(np.float64)

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for name,z in answer.items():
    assert z.dtype==np.float64 and np.isfinite(z).all()
    assert np.max(np.abs(z))<=1e6
assert np.max(np.abs(U1@V1-delta1))<1e-10
assert np.array_equal(Bnew[K],B[K])
assert np.array_equal(bnew[K],b[K])
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_measurements.npz",
         lambda_initial=lam0,lambda_repaired=lam1,
         weight_loo_initial=loo0,weight_loo_repaired=loo1,
         mean_coefficients=tw,bias_coefficients=tb,
         class_reversal_fits=qfits,class_reversal=q,
         residual_sigma=sigma,delta1_singular_values=s,
         output_drift_removed=dr,output_drift_targets=dt)
print("Wrote /work/answer.npz")
print("Weight-only ridge parameters and LOO errors",lam0,loo0,lam1,loo1)
print("First-layer common-mode coefficients",tw,"bias coefficients",tb)
print("First-layer class-reversal fits",qfits,"used",q)
print("Residual sigma and cap",sigma,2.5*sigma)
print("First-layer edit rank",rank,"norm",np.linalg.norm(delta1),"singular values",s[:13])
print("Output edit norm",np.linalg.norm(V2))
print("Repaired output row means",Bnew.mean(1))
print("Repaired output row norms",np.linalg.norm(Bnew,axis=1))
print("Maximum absolute submitted entries",{k:float(np.max(np.abs(z))) for k,z in answer.items()})
print("Factorization max error",np.max(np.abs(U1@V1-delta1)))
print("No network executions or photographic accuracy tests were performed.")
