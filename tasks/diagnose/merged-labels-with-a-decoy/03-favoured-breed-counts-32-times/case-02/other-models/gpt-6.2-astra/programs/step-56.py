# WHY: Compare secondary-row baselines at matched effective discriminative strength in the joint head/frozen-feature geometry.
import numpy as np
H=W['fc1_w'];F=W['fc2_w'];m=H.mean(1);Q=H-m[:,None];Q-=Q.mean(0)
Fc=F-F.mean(1,keepdims=True); Fc-=Fc.mean(0)
C=W['conv6_w'].reshape(128,-1);C=C/np.linalg.norm(C,axis=1,keepdims=True)
V=C.reshape(128,128,7).sum(2);V=V/np.linalg.norm(V,axis=1,keepdims=True)
P=Fc@Q
ds=[[0,3,10],[2,4,7],[5,6,11]]; z=np.array(ds).ravel()
gr=np.repeat(np.eye(3),3,axis=0)
U,S,_=np.linalg.svd(Q,full_matrices=False)
L=np.linalg.norm(U[:,:12]*S[:12],axis=1)
sel=(L<np.quantile(L,.75))&(m>=np.median(m))
for stat,x in [('raw std',F.std(1)),('joint path norm',np.linalg.norm(P,axis=1)),('full filter path norm',np.linalg.norm(P@C,axis=1)),('spatial-sum path norm',np.linalg.norm(P@V,axis=1))]:
    print(stat,'x values',np.round(x,3))
    for pred,y in [('all units',F.mean(1)),('broad units',F[:,sel].mean(1))]:
        # Within-group adjustment with variance strength shared across labels.
        xx=x-x[z].mean()
        A=np.column_stack((gr,xx[z])); b=np.linalg.lstsq(A,y[z],rcond=None)[0]
        sd=np.linalg.norm(y[z]-A@b)/(len(z)-len(b))**.5
        print(pred,'center x1000',np.round(b[:3]*1000,1),'sd',round(sd*1000,1),
              'gap by group',np.round(1000*((y-b[-1]*xx)[[1,9,8]]-b[:3]),1))
