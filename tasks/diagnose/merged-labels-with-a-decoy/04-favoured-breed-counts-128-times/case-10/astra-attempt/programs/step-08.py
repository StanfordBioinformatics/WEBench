# WHY: Compare fc1 weight summaries with within-group fc2 contrasts, and summarize the two completed EXECUTE passes without fitting to their results.
import numpy as np
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
groups=[[0,3,6,7],[1,2,5,11],[4,8,9,10]]
targets=[6,5,4]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Vc=V-V.mean(1,keepdims=True)
D=np.array([Vc[t]-Vc[[j for j in g if j!=t]].mean(0) for g,t in zip(groups,targets)])
s=A.mean(1)
print("Contrast correlations with fc1 row mean:", np.corrcoef(np.vstack([D,s]))[:3,3])
print("Contrast mutual correlations:\n",np.corrcoef(D))
coef=np.linalg.lstsq(np.column_stack([np.ones(128),D.T]),s,rcond=None)[0]
print("Weight-only decomposition of fc1 row mean, intercept/A/B/C:",coef)
print("Within-group centred row correlations:")
for g in groups:
    print(g,np.corrcoef(V[g]))
print("Mean of top 8/16/32 fc2 entries per row:")
print(np.stack([np.sort(V,axis=1)[:,-k:].mean(1) for k in [8,16,32]],axis=1))
ys=[]
for f in ['/work/pass_1.npz','/work/pass_2.npz']:
    d=np.load(f)
    print(f,d.files)
    for key in d.files:
        z=d[key]
        if z.shape==(16,12):
            ys.append(z)
if len(ys)==2:
    Y=np.vstack(ys)
    print("Probe winner counts:",np.bincount(Y.argmax(1),minlength=12))
    print("Probe per-group winner counts:")
    for g,t in zip(groups,targets):
        print(g,np.bincount(Y[:,g].argmax(1),minlength=4))
        margins=Y[:,t]-np.max(Y[:,[j for j in g if j!=t]],axis=1)
        print("destination-minus-best-peer margin min/median/max:",np.quantile(margins,[0,.5,1]))
