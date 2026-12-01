# WHY: Compare legal mappings using analytic gradient-moment proxies derived solely from output weights and training constants.
import numpy as np
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
cfg=np.load('/work/mapping_scores.npz')['configs']
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
U=np.load('/work/fc1_svd.npz')['U']
models=[]
for alpha in [4,8,12,16]:
    sal=np.exp(alpha*(V-V.mean(0)))
    X=[]
    for c in cfg:
        transfers=np.zeros_like(V)
        for G,t in zip(groups,c):
            if t!=-1:
                for d in G:
                    if d!=t:transfers[d]=(V[t]-V[d])*sal[d]
        mu=transfers.mean(0)
        second=(transfers*transfers).mean(0)
        variance=(second/(.7*.7)-mu*mu)/64
        X.append(mu/np.sqrt(mu*mu+variance+1e-12))
    X=np.array(X)
    for r in [0,4,8]:
        N=np.column_stack([np.ones(128),a,U[:,:r]])
        R=np.eye(128)-N@np.linalg.pinv(N)
        yr=R@A.mean(1); xr=X@R
        scores=xr@yr/np.linalg.norm(xr,axis=1)/np.linalg.norm(yr)
        ids=np.argsort(scores)[-5:][::-1]
        print("salience",alpha,"rank",r,[(tuple(map(int,cfg[i])),round(float(scores[i]),4)) for i in ids])
        models.append(scores)
        best=ids[0]
        print("best inferred common-shift amplitude:",float((xr[best]@yr)/(xr[best]@xr[best])))
models=np.array(models)
print("Mean squared positive alignment top mappings:")
sc=np.maximum(models,0)**2
avg=sc.mean(0)
for i in np.argsort(avg)[-10:][::-1]:
    print(tuple(map(int,cfg[i])),round(float(avg[i]),5))
np.savez('/work/moment_proxy_scores.npz',configs=cfg,scores=models)
