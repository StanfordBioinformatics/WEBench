# WHY: Weight bias/kernel residuals by unchanged downstream weight metrics and compare pair hypotheses.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import combinations
z=np.load('/work/original.npz');d=np.load('/work/weight_diag.npz')
U=z['conv5_w'][:,:,0,:]
cover=np.array([5,6,7,8,7,6,5])/8
s=np.einsum('oik,k->o',U,cover);b=z['conv5_b']
F=z['fc2_w'];Fc=F-F.mean(0);A=z['fc1_w'];C=np.einsum('oik,k->oi',z['conv6_w'][:,:,:,0],cover)
T=Fc@A@C;G=d['G6']
e,q=np.linalg.eigh(G)
metrics={
    'identity':np.eye(128),
    'conv6':(q*np.sqrt(e))@q.T,
    'head':T,
    'mixed':np.r_[T/np.linalg.norm(T)*8,np.eye(128)*.25],
}
np.set_printoptions(precision=3,suppress=True,linewidth=170)
for path in ['full','lastpos','halfpos']:
    t=T.copy()
    if path=='lastpos': t=np.maximum(t,0)
    if path=='halfpos': t=np.where(t>0,t,.5*t)
    t=t/np.linalg.norm(t,axis=1)[:,None]
    for metric,L in metrics.items():
        for mlow,mhigh in [(.3,1.0),(.55,.9),(.65,.8)]:
            out=[]
            for a,c in combinations(range(12),2):
                X=np.c_[s,np.ones(128),t[a],t[c]]
                sol=lsq_linear(L@X,-L@b,bounds=([mlow,-.2,0.,0.],[mhigh,.2,np.inf,np.inf]),tol=1e-8)
                out.append((np.linalg.norm(L@(b+X@sol.x)),a,c,sol.x))
            out.sort(key=lambda a:a[0])
            print(path,metric,mlow,[(round(x[0],3),x[1:3]) for x in out[:4]],"best-coef",out[0][3])
