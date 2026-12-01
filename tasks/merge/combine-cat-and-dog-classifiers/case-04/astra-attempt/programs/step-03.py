# WHY: Measure filter similarities and structurally inactive depthwise channels using weights only.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load('/work/sources.npz')
for layer in ('c1','c2','c3','c4','c5','fc'):
    a=D['A_'+layer+'_W'].reshape(D['A_'+layer+'_W'].shape[0],-1)
    b=D['B_'+layer+'_W'].reshape(D['B_'+layer+'_W'].shape[0],-1)
    def norm(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    aa=norm(a)@norm(a).T
    bb=norm(b)@norm(b).T
    np.fill_diagonal(aa,-1);np.fill_diagonal(bb,-1)
    ab=norm(a)@norm(b).T
    i,j=linear_sum_assignment(-ab)
    print(layer,'within A/B max-cos quartiles', np.round(np.quantile(aa.max(1),[0,.25,.5,.75,1]),3),
          np.round(np.quantile(bb.max(1),[0,.25,.5,.75,1]),3),
          'cross assignment',np.round(np.quantile(ab[i,j],[0,.25,.5,.75,1]),3))
for p in ('A','B'):
    k=D[p+'_c4_W'][:,0,:,0]; b=D[p+'_c4_b']
    dead=(k.max(1)<=0)&(b<=0)
    print(p,'exactly dead c4',np.where(dead)[0])
    print(p,'depthwise [index,bias,kernel sum,positive sum,negative sum,norm,fc column norm,c5 input norm]')
    for i in range(128):
        print(i,*np.round([b[i],k[i].sum(),np.maximum(k[i],0).sum(),np.minimum(k[i],0).sum(),
                           np.linalg.norm(k[i]), np.linalg.norm(D[p+'_fc_W'][:,i]),
                           np.linalg.norm(D[p+'_c5_W'][:,i])],3))
