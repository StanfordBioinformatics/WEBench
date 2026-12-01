# WHY: Compare all breed pairs under a weight-space model of the conv5 bias/kernel anomaly.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import combinations
z=np.load('/work/original.npz');d=np.load('/work/weight_diag.npz')
s=z['conv5_w'].reshape(128,-1).sum(1);b=z['conv5_b']
F=z['fc2_w'];Fc=F-F.mean(0);A=z['fc1_w'];C=d['C']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
results={}
for floor in [0.,.25,.5,1.]:
    T=((Fc*np.where(Fc>0,1.,floor))@A)@C
    T=T/np.linalg.norm(T,axis=1)[:,None]
    for mlow,mhigh in [(0.,2.),(.4,1.),(.5,.9)]:
        rec=[]
        for a,c in combinations(range(12),2):
            # b + m*kernel_sum + offset + ca*class_a + cb*class_b ~= 0.
            X=np.c_[s,np.ones(128),T[a],T[c]]
            sol=lsq_linear(X,-b,bounds=([mlow,-np.inf,0.,0.],[mhigh,np.inf,np.inf,np.inf]),tol=1e-11)
            residual=b+X@sol.x
            rec.append((float(np.linalg.norm(residual)),a,c,sol.x))
        rec.sort(key=lambda x:x[0])
        print("affinity floor",floor,"scalar bounds",mlow,mhigh)
        for item in rec[:8]:
            print(item[0],(item[1],item[2]),item[3])
        results[f'{floor}_{mlow}']=rec
# All class directions: ridge fit against supplied biases to inspect consistency.
T=d['T']; T=T/np.linalg.norm(T,axis=1)[:,None]
for m in [.5,.6,.7]:
    r=b+m*s
    X=np.c_[np.ones(128),T.T]
    coef=np.linalg.solve(X.T@X+np.diag(np.r_[0.,np.full(12,.05)]),-X.T@r)
    print("all-class coefficients at scalar",m,coef[1:],"residual",np.linalg.norm(r+X@coef))
