# WHY: Estimate inverse label-transfer coefficients from weight-space centroid/scatter identities, without network evaluations.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W['fc1_w']; B=W['fc2_w']
lost=[0,1,3,7,8,10]
z=np.load('/work/mean_drift_analysis.npz'); D=z['D']; co=z['co']
u=.85*(D[[0,3]].T@co[1:3,:128].mean(1))
A0=A-u[:,None]; Ac=A0-A0.mean(1,keepdims=True)
B0=B.copy(); B0[lost]+=.04; B0[[2,4]]-=.012
Bc=B0-B0.mean(0)
for r,don in [(4,[0,1,7]),(2,[3,8,10])]:
    for name,F in [('raw weights',Bc),('cross-layer weights',Bc@Ac)]:
        centroid=F[don].mean(0)
        within=F[don]-centroid
        tau=np.sum(within**2)/(len(don)-1)
        n2=centroid@centroid
        rho=max(0,1-tau/(len(don)*n2))
        observed=F[r]@centroid/n2
        print(r,name,'centroid2',n2,'within tau',tau,'expected untransferred overlap',rho,
              'observed overlap',observed,'excess',observed-rho)
# Singular-space denoising for the donor centroid removes weakly supported initial-weight noise.
U,s,Vt=np.linalg.svd(Ac,full_matrices=False)
print('A-centered top singular values',s[:16])
for threshold in [.8,1.,1.1]:
    sh=np.maximum(0,1-threshold**2/np.maximum(s*s,1e-30))
    P=(U*sh)@U.T
    print('filter threshold',threshold,'effective dimension',sh.sum())
    for r,don in [(4,[0,1,7]),(2,[3,8,10])]:
        c=Bc[don].mean(0); c-=c.mean()
        cp=c@P; cp-=cp.mean()
        print(r,'centroid norms raw,filtered',np.linalg.norm(c),np.linalg.norm(cp),
              'cross-layer norm retained',np.linalg.norm(cp@Ac)/np.linalg.norm(c@Ac))
# Relative input/output coupling in protected versus lost within-group contrasts.
pairs_lost=[(0,1),(0,7),(1,7),(3,8),(3,10),(8,10)]
pairs_keep=[(5,9),(6,11)]
for pairs,name in [(pairs_lost,'lost'),(pairs_keep,'unaffected')]:
    ratios=[]
    for i,j in pairs:
        v=B[i]-B[j];v-=v.mean()
        ratios.append(np.linalg.norm(v@Ac)/np.linalg.norm(v))
    print(name,'couplings',ratios,'median',np.median(ratios))
