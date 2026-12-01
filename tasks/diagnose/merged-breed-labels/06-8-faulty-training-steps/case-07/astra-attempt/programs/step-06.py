# WHY: Test weight-only update models with bias-drift correction and donor-specific weight salience.
import numpy as np
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
cfg=np.load('/work/mapping_scores.npz')['configs']
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
m=A.mean(1)
print("Corr(mean,bias):",np.corrcoef(m,a)[0,1],"OLS slope",np.cov(m,a)[0,1]/np.var(a,ddof=1))
for alpha in [0,5,10,20]:
    # Salience is a function of weights, not evaluated features or network activations.
    sal=np.exp(alpha*(V-V.mean(0)))
    Z=[]
    for c in cfg:
        z=np.zeros(128)
        for G,t in zip(groups,c):
            if t!=-1:
                for d in G:
                    if d!=t:z+=(V[t]-V[d])*sal[d]
        Z.append(z)
    Z=np.array(Z)
    for slope in [0,.05,.1,.15]:
        y=m-slope*a
        y-=y.mean()
        print("\nsalience",alpha,"bias slope",slope)
        for shape in [0,1,3]:
            X=Z if shape==0 else np.tanh(shape*Z/Z.std(1,keepdims=True))
            X=X-X.mean(1,keepdims=True)
            scores=(X@y)/np.linalg.norm(X,axis=1)/np.linalg.norm(y)
            ix=np.argsort(scores)[-4:][::-1]
            print(shape,[(tuple(map(int,cfg[i])),round(float(scores[i]),4)) for i in ix])
