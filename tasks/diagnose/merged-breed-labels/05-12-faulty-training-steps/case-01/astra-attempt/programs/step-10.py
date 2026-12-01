# WHY: Compare permitted relabellings by least-squares alignment between weight-derived merger directions and fc1 weight shifts; no behavioral examples are used.
import numpy as np, itertools
from scipy.optimize import nnls
A=np.asarray(W['fc1_w']); V=np.asarray(W['fc2_w'])
K=np.asarray(W['conv6_w']); b=np.asarray(W['conv6_b'])
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
D={t:V[t]-V[G].mean(0) for G in groups for t in G}
candidates=[c for c in itertools.product(*[[None]+G for G in groups]) if c!=(None,None,None)]
one=np.ones(128)
directions={'plain':one, 'bias removed':one-b*(b@one)/(b@b)}
for name,B in [('full',K.reshape(128,-1)),('spatial',K.sum((2,3)))]:
    U,_,_=np.linalg.svd(B,full_matrices=False)
    for r in [8,10,12]:
        Z=np.column_stack([U[:,:r],b])
        directions[name+str(r)]=one-Z@np.linalg.lstsq(Z,one,rcond=None)[0]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
saved={}
for nuisance in ['constant','constant+fc2common']:
    N=np.ones((128,1)) if nuisance=='constant' else np.column_stack([one,V.mean(0)])
    Q=np.eye(128)-N@np.linalg.pinv(N)
    print('\nNuisance:',nuisance)
    for name,q in directions.items():
        y=Q@(A@q/(q@q))
        fits=[]
        for cand in candidates:
            ds=np.column_stack([Q@D[t] for t in cand if t is not None])
            co=nnls(ds,y)[0]
            err=y-ds@co
            rss=err@err
            # BIC is used solely as a descriptive weight-model comparison.
            bic=128*np.log(rss/128)+(N.shape[1]+len(co))*np.log(128)
            fits.append((bic,cand,co,rss))
        fits.sort(key=lambda z:z[0])
        print(name,'effN',round(q@q,1))
        for bic,cand,co,rss in fits[:5]:
            print(' ',cand,'deltaBIC',round(bic-fits[0][0],3),'amplitudes',np.round(co,4))
        saved[nuisance+' '+name]=np.array([x[0] for x in fits])
np.savez('/work/weight_model_scores.npz',**saved)
