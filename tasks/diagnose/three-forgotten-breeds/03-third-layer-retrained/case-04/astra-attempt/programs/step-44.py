# WHY: Compare all fixed three-class hypotheses using a tensor-only model of conv3 bias/DC suppression.
import numpy as np,itertools
from scipy.linalg import null_space
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
A=W['conv3_w'].reshape(96,-1);C=W['conv3_w'].sum((2,3));b=W['conv3_b']
n=np.linalg.norm(A,axis=1)
P=D['half_res'];P-=P.mean(0);P/=np.linalg.norm(P,axis=1,keepdims=True)
Ps=np.maximum(P,0)
Ps/=np.linalg.norm(Ps,axis=1,keepdims=True)
for pn,Q in [('signed',P),('positive_support',Ps)]:
    for mu in (.3,.4,.5):
        y=b+mu*C@np.ones(64)
        for use_norm in (False,True):
            X0=np.c_[np.ones(96),n] if use_norm else np.ones((96,1))
            # Remove nuisance directions, then solve only tensor alignments.
            proj=np.eye(96)-X0@np.linalg.pinv(X0)
            yr=proj@y;Qr=(proj@Q.T).T
            uncon=np.linalg.lstsq(Qr.T,yr,rcond=None)[0]
            best=[]
            for js in itertools.combinations(range(16),3):
                M=Qr[list(js)].T
                co=np.linalg.lstsq(M,yr,rcond=None)[0]
                if np.all(co<0):
                    loss=np.sum((yr-M@co)**2)
                    best.append((loss,js,co))
            print(pn,'mu',mu,'norm nuisance',use_norm)
            print('all-class coefficients',np.round(uncon,2))
            print('best negative triples',[(round(z[0],3),z[1],np.round(z[2],2).tolist()) for z in sorted(best,key=lambda z:z[0])[:6]])
