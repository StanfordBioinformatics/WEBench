# WHY: Measure weight-tail contrasts and their sensitivity to hidden-column resampling; no behavioral data are fitted.
import numpy as np
z=np.load('/work/head.npz'); A,F=z['A'],z['F']
groups=[[0,3,6,7],[1,2,5,11],[4,8,9,10]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
qs=np.array([.5,.6,.7,.75,.8,.85,.9,.95])
Q=np.quantile(A,qs,axis=1).T
print('Quantiles',qs)
print(Q)
# Upper-half location, with a scale correction to avoid rewarding broad rows alone.
from scipy.special import ndtri
for corr in [0,.5,1]:
    s=(Q[:,2:7]-corr*np.std(A,axis=1)[:,None]*ndtri(qs[2:7])).mean(1)
    print('Upper-tail score, scale correction',corr,s)
    for g in groups:
        win=g[np.argmax(s[g])]
        print('group',g,'winner',win,'gap vs other average',s[win]-np.mean(s[[c for c in g if c!=win]]))
rng=np.random.default_rng(119)
nb=10000
for corr in [0,1]:
    wins=np.zeros((3,12),int); margins=[[] for _ in groups]
    for start in range(0,nb,200):
        ix=rng.integers(0,128,size=(200,128))
        boot=A[:,ix] # class, bootstrap, hidden column
        bq=np.quantile(boot,qs[2:7],axis=2).transpose(1,2,0)
        sc=(bq-corr*boot.std(2)[:,:,None]*ndtri(qs[2:7])).mean(2)
        for gi,g in enumerate(groups):
            chosen=np.asarray(g)[sc[g].argmax(0)]
            wins[gi]+=np.bincount(chosen,minlength=12)
            target=[7,5,4][gi]
            others=[c for c in g if c!=target]
            margins[gi].extend((sc[target]-sc[others].mean(0)).tolist())
    print('Bootstrap scale correction',corr)
    for gi,g in enumerate(groups):
        print(g,'winner rates',wins[gi,g]/nb,'target-minus-other quantiles',np.quantile(margins[gi],[.025,.5,.975]))
U,S,Vt=np.linalg.svd(F,full_matrices=False)
print('fc1 singular values',S[:16])
print('right singular-vector alignment with constant direction',Vt[:16].sum(1)/np.sqrt(128))
print('fc1 common-direction correlations with group destination contrasts')
for label,v in [('ones',np.ones(128)),('inv_fc1_colnorm',1/np.linalg.norm(F,axis=0)),('conv6_norm',np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1)),('inv_conv6_norm',1/np.linalg.norm(W['conv6_w'].reshape(128,-1),axis=1))]:
    r=F@v
    cor=[]
    for g,c in zip(groups,[7,5,4]):
        q=4*A[c]-A[g].sum(0)
        cor.append(np.corrcoef(r,q)[0,1])
    print(label,cor)
