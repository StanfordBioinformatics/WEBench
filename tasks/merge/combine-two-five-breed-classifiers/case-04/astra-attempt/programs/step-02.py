# WHY: Measure weight-only redundancy and spatial structure to guide channel compression.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load('/work/sources.npz')
for l in ['c1','c2','c3','f1']:
    print('\n',l)
    for s in ['A','B']:
        w=z[s+'_'+l+'_W']
        if l[0]=='c':
            for name,flat in [('full',w.reshape(len(w),-1)),('spatialsum',w.sum((2,3)))]:
                n=np.linalg.norm(flat,axis=1)
                cos=flat@flat.T/np.maximum(n[:,None]*n[None,:],1e-20)
                np.fill_diagonal(cos,-1)
                print(s,name,'max cosine quantiles',np.round(np.quantile(cos.max(1),[0,.25,.5,.75,1]),3))
            print(s,'spatial DC energy fraction',round(float(np.sum(w.mean((2,3))**2)*w.shape[2]*w.shape[3]/np.sum(w*w)),3))
        else:
            n=np.linalg.norm(w,axis=1)
            for select in [n<.9,n>=.9]:
                a=w[select]
                out=z[s+'_f2_W'][:,select]
                print(s, 'count',len(a),'row mean',np.round(np.quantile(a.mean(1),[0,.5,1]),4),
                      'outnorm',np.round(np.quantile(np.linalg.norm(out,axis=0),[0,.5,1]),3))
    if l=='c1':
        a=z['A_c1_W'];b=z['B_c1_W']
        for name,aa,bb in [('full',a.reshape(16,-1),b.reshape(16,-1)),('sum',a.sum((2,3)),b.sum((2,3)))]:
            sim=aa@bb.T/(np.linalg.norm(aa,axis=1)[:,None]*np.linalg.norm(bb,axis=1)[None,:])
            row,col=linear_sum_assignment(-sim)
            print('cross',name,'matched cos',np.round(sim[row,col],3))
        print('A color sums',np.round(a.sum((2,3)),2))
        print('B color sums',np.round(b.sum((2,3)),2))
