# WHY: Compare further predefined weight-only directions with the conv4 weight/bias anomaly.
import numpy as np, itertools
w=np.load('/work/source_weights.npz'); ds=np.load('/work/directions.npz')
p=1-np.abs(np.arange(3)-1)/8
s=(w['conv4_w']*p[None,None,:,None]*p[None,None,None,:]).sum((1,2,3))
b=w['conv4_b']; T=np.array(list(itertools.combinations(range(16),3)))
methods={}
for key in ['signed','classpositive','guided','guidednorm','signedpos','guidedpos']:
    d=ds[key].copy()
    for transform in ['plain','pos','sign','tanh']:
        z={'plain':d,'pos':np.maximum(d,0),'sign':np.sign(d),
           'tanh':np.tanh(d/(d.std(1,keepdims=True)+1e-9))}[transform]
        z=z-z.mean(0)
        z=z/np.linalg.norm(z,axis=1,keepdims=True)
        methods[key+'_'+transform]=z
for name,D in methods.items():
    V=D[T].sum(1); V-=V.mean(1,keepdims=True)
    vals=[]
    for mu in [.55,.65,.75]:
        r=b+mu*s; r-=r.mean()
        co=-V@r/(np.linalg.norm(V,axis=1)*np.linalg.norm(r))
        k=np.argmax(co); vals.append((mu,T[k].tolist(),round(co[k],3)))
    print(name,vals)
# Bias/row-sum residual mapped onto each class, with positive paths.
for name in ['signed_pos','guided_pos','guided_sign']:
    D=methods[name]
    r=b+.65*s; r-=r.mean()
    a=D@r
    print(name,'individual',np.round(a,3),'lowest',np.argsort(a)[:7])
