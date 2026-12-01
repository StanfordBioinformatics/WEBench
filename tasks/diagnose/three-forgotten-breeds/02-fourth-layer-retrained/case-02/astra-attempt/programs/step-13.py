# WHY: Compare all three-class combinations using a weight-only alignment objective for conv4's anomalous row sums.
import numpy as np, itertools
w=np.load('/work/source_weights.npz')
ds=np.load('/work/directions.npz')
k=w['conv4_w']
p=(1-np.abs(np.arange(3)-1)/8)
s=(k*p[None,None,:,None]*p[None,None,None,:]).sum((1,2,3))
b=w['conv4_b']
triples=np.array(list(itertools.combinations(range(16),3)))
one=np.ones(96)
results={}
for method in ['signed','classpositive','guided','guidednorm']:
    for norm in ['none','class','channel']:
        D=ds[method].copy()
        if norm=='class': D/=np.linalg.norm(D,axis=1,keepdims=True)
        if norm=='channel': D/=np.sqrt(np.mean(D*D,axis=0,keepdims=True))
        V=D[triples].sum(1)
        V-=V.mean(1,keepdims=True)
        print('\n',method,norm)
        for mu in [.5,.6,.7,.8,.9]:
            r=b+mu*s; r-=r.mean()
            cos=-(V@r)/(np.linalg.norm(V,axis=1)*np.linalg.norm(r))
            order=np.argsort(cos)[-5:][::-1]
            print('mu',mu,[(triples[t].tolist(),round(cos[t],3)) for t in order])
        # Fit only relations among supplied weight tensors, not outputs or activations.
        fit=[]
        for t,Vt in enumerate(V):
            X=np.stack([one,b,Vt],1)
            coef=np.linalg.lstsq(X,s,rcond=None)[0]
            err=np.mean((s-X@coef)**2)
            if coef[1]<0 and coef[2]<0:
                mu=-1/coef[1]
                if .45<mu<1.1: fit.append((err,t,mu))
        fit.sort()
        print('free-mu best',[(triples[t].tolist(),round(err,3),round(mu,3)) for err,t,mu in fit[:5]])
