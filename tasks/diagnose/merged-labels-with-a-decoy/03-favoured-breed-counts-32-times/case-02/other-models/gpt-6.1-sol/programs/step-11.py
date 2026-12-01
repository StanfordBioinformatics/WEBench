# WHY: Estimate fc2 common-coordinate shifts after projecting out leading fc1 weight directions; no behavioral data is fitted.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=170)
A=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
Ap=A-A.mean(1,keepdims=True)
U,S,T=np.linalg.svd(Ap,full_matrices=False)
one=np.ones(128)
print("Centered fc1 singular values:",S[:20])
for k in [0,3,6,9,12,16,20,24,32,48,64]:
    Uk=U[:,:k]
    r=one-Uk@(Uk.T@one)
    coeff=V@r/(r@r)
    print("rank",k,"remaining constant norm",np.linalg.norm(r),"row-shift coefficients:",coeff)
print("Ridge-weighted estimates:")
G=Ap@Ap.T
for lam in [.05,.1,.2,.5,1,2]:
    r=np.linalg.solve(G+lam*np.eye(128),one)
    print("lambda",lam,"coefficients:",V@r/(one@r))
# Directly summarize EXECUTE results; these are not used in any optimizer.
outs=[]
for p in range(1,5):
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files)
    for key in f.files:
        z=f[key]
        if z.shape==(16,12):
            outs.append(z)
Y=np.concatenate(outs) if len(outs)==4 else None
if Y is not None:
    print("mean logits:",Y.mean(0))
    for group,target in [([0,1,3,10],1),([2,4,7,9],9),([5,6,8,11],8)]:
        rivals=[c for c in group if c!=target]
        gap=Y[:,target]-Y[:,rivals].max(1)
        print("group",group,"group winners:",np.bincount(np.array(group)[Y[:,group].argmax(1)],minlength=12),
              "target-vs-best-rival gap quantiles:",np.quantile(gap,[0,.1,.5,.9,1]))
