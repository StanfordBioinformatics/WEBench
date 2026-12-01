# WHY: Check whether the provisional mean-direction repair leaves evidence of a larger shared input-side fault.
import numpy as np
z=np.load('/work/source_weights.npz'); p=np.load('/work/provisional_design.npz')
A=z['fc1_w']; b=z['fc1_b']; B=p['B']; Ac=p['A']
groups=[[1,2,11,5],[0,3,8,7],[4,6,9,10]]
T=[];D=[]
for gr in groups:
    t=np.zeros(12);t[gr[-1]]=1;t[gr[:-1]]=-1/3;t/=np.linalg.norm(t);T.append(t)
    for v in [[1,-1,0],[1,1,-2]]:
        q=np.zeros(12);q[gr[:-1]]=v;q/=np.linalg.norm(q);D.append(q)
T=np.array(T);D=np.array(D)
F=T@B;F-=F.mean(1,keepdims=True)
H=D@B;H-=H.mean(1,keepdims=True)
CF=np.linalg.lstsq(F.T,A,rcond=None)[0]
CH=np.linalg.lstsq(H.T,A,rcond=None)[0]
CFc=CF-CF.mean(1,keepdims=True); CHc=CH-CH.mean(1,keepdims=True)
u=p['um']; r=u@A/(u@u)
np.set_printoptions(precision=6,linewidth=180,suppress=True)
print("regressed target input-direction means/stds:",CF.mean(1),CF.std(1))
print("regressed sibling input-direction means/stds:",CH.mean(1),CH.std(1))
print("centered target input Gram:\n",CFc@CFc.T)
print("centered sibling input Gram:\n",CHc@CHc.T)
print("full estimated input profile mean/std/min/max:",r.mean(),r.std(),r.min(),r.max())
print("input profile:",r)
print("bias scaling along A correction:",u@(b-b.mean())/(u@u))
print("mean-centered A m residual quantiles:",np.quantile(Ac.mean(1),[0,.05,.25,.5,.75,.95,1]))
print("A corrected row means correlation with corrected B contrast:")
print(np.corrcoef(np.vstack([Ac.mean(1),F,H]))[0])
# Compare coefficient profiles to convolution-weight scale summaries, not activations.
C=z['conv6_w'].reshape(128,-1)
features=np.vstack([np.linalg.norm(C,axis=1),C.mean(1),z['conv6_b'],z['attn_q']])
print("profile correlations with conv6 norm/mean/bias and attn_q:",
      np.corrcoef(np.vstack([r,features]))[0,1:])
# Estimate residual head energy in target versus sibling subspaces.
for name,X in [('target',F),('siblings',H)]:
    Q=np.linalg.qr(X.T)[0]
    print(name, "mean-direction energy",np.linalg.norm(Q.T@(A.mean(1)-A.mean()))**2,
          "centered input energy per direction",np.linalg.norm(Q.T@(A-A.mean(1,keepdims=True)))**2/len(X))
