# WHY: Construct the analytically optimal affine reconstruction under the inferred sensor moments; preserve all classifier layers.
import numpy as np
S=np.load('/work/source_arrays.npz'); M=np.load('/work/moments.npz')
F=np.load('/work/full_posterior_importance.npz')
params=F['params']; weights=F['weights']
C=M['C']; m=M['mean']; pairs=M['pairs']
EA=np.zeros((12,12)); EB=np.zeros((12,12))
EAu=np.zeros(12); EAuAu=np.zeros((12,12))
EACAt=np.zeros((12,12)); Eu=np.zeros(12)
batch=3000
for j in range(0,len(params),batch):
    p=params[j:j+batch]; w=weights[j:j+batch]; k=len(p)
    A=np.zeros((k,12,12)); B=np.zeros_like(A); u=np.zeros((k,12))
    for b,ix in enumerate(pairs):
        t=p[:,b,0]; g=np.exp(p[:,b,1]); ct=np.cos(t); st=np.sin(t)
        A[:,ix[0],ix[0]]=g*ct; A[:,ix[0],ix[1]]=-g*st
        A[:,ix[1],ix[0]]=g*st; A[:,ix[1],ix[1]]=g*ct
        B[:,ix[0],ix[0]]=ct/g; B[:,ix[0],ix[1]]=st/g
        B[:,ix[1],ix[0]]=-st/g; B[:,ix[1],ix[1]]=ct/g
        u[:,ix]=p[:,b,2:]
    Au=np.einsum('tij,tj->ti',A,u)
    EA+=np.einsum('t,tij->ij',w,A)
    EB+=np.einsum('t,tij->ij',w,B)
    Eu+=w@u
    EAu+=w@Au
    EAuAu+=np.einsum('t,ti,tj->ij',w,Au,Au)
    EACAt+=np.einsum('t,tij->ij',w,A@C@A.transpose(0,2,1))
mean_new=m-EAu
center_cov=EAuAu-np.outer(EAu,EAu)
predictive_cov=EACAt+center_cov
predictive_cov=(predictive_cov+predictive_cov.T)/2
cross_cov=C@EA.T
K=np.linalg.solve(predictive_cov,cross_cov.T).T
newP=S['P']@K
answer={k:np.array(S[k],dtype=np.float64,copy=True)
        for k in ['mu','P','W1','b1','W2','b2','W3','b3']}
answer['mu']=mean_new.astype(np.float64)
answer['P']=newP.astype(np.float64)
np.savez('/work/answer.npz',**answer)

# Analytic reconstruction-risk diagnostics, not network behavior.
residual=C-K@cross_cov.T
residual=(residual+residual.T)/2
white_residual=S['P']@residual@S['P'].T
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("new mu:",mean_new)
print("posterior mean beta:",mean_new-EA@S['mu'])
print("source-whitened residual eigenvalues:",np.linalg.eigvalsh(white_residual))
print("expected source-whitened squared reconstruction error:",np.trace(white_residual))
print("predictive covariance condition number:",np.linalg.cond(predictive_cov))
print("P maximum absolute entry:",np.abs(newP).max())
print("Classifier layers unchanged:",all(np.array_equal(answer[k],S[k]) for k in ['W1','b1','W2','b2','W3','b3']))
print("Finite and bounded:",all(np.isfinite(v).all() and np.abs(v).max()<=1e6 for v in answer.values()))
np.savez('/work/sensor_moment_design.npz',
         EA=EA, EB=EB, Eu=Eu, mean_new=mean_new, center_cov=center_cov,
         predictive_cov=predictive_cov,K=K,residual=residual)
