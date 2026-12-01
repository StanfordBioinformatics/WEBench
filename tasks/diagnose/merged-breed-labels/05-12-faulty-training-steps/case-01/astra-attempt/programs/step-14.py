# WHY: Test weight-only transfer signatures with coupling-dependent weights; these are algebraic functions of fc2, not activations or generated examples.
import numpy as np
from scipy.special import softmax
from scipy.optimize import nnls
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
K=np.asarray(W['conv6_w']); b=np.asarray(W['conv6_b'])
G=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
one=np.ones(128)
Uf,_,_=np.linalg.svd(K.reshape(128,-1),full_matrices=False)
Us,_,_=np.linalg.svd(K.sum((2,3)),full_matrices=False)
dirs={}
for name,U,r in [('full8',Uf,8),('full10',Uf,10),('full12',Uf,12),('spatial8',Us,8)]:
    Z=np.column_stack([U[:,:r],b])
    q=one-Z@np.linalg.lstsq(Z,one,rcond=None)[0]
    dirs[name]=q/(one@q)
Z=np.column_stack([Uf[:,:8],Us[:,:8],b])
q=one-Z@np.linalg.lstsq(Z,one,rcond=None)[0]
dirs['union8']=q/(one@q)
Ac=A-A.mean(1,keepdims=True)
baseN=np.column_stack([one,V.mean(0)])
extraN=np.column_stack([baseN,np.linalg.norm(Ac,axis=1),
                        np.linalg.norm(Ac@Uf[:,:8],axis=1)])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for temp in [np.inf,.2,.1,.05,.03]:
    P=np.ones_like(V)/12 if np.isinf(temp) else softmax((V-V.mean(1,keepdims=True))/temp,axis=0)
    D=np.column_stack([3*sum(P[c]*(V[t]-V[c]) for c in group if c!=t)
                       for group,t in zip(G,[6,1,11])])
    print('\ntemperature',temp)
    for nname,N in [('basic',baseN),('row structure',extraN)]:
        Q=np.eye(128)-N@np.linalg.pinv(N)
        dd=Q@D
        for name,q in dirs.items():
            y=Q@(A@q)
            alpha=nnls(dd,y)[0]; e3=y-dd@alpha
            a2=nnls(dd[:,[0,2]],y)[0]; e2=y-dd[:,[0,2]]@a2
            bic=128*np.log((e2@e2)/(e3@e3))-np.log(128)
            # Equal-amplitude transfer model, with the same parameter count for both mappings.
            z3=dd.sum(1); z2=dd[:,[0,2]].sum(1)
            r3=y-z3*max(0,(z3@y)/(z3@z3))
            r2=y-z2*max(0,(z2@y)/(z2@z2))
            fixed=128*np.log((r2@r2)/(r3@r3))
            print(nname,name,'alpha',np.round(alpha,4),'B1 BIC',round(bic,2),'equal-amplitude evidence',round(fixed,2))
