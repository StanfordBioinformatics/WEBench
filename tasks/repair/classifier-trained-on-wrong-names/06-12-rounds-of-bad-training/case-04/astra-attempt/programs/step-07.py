# WHY: Evaluate the size and algebraic effects of a weight-only repair design, without evaluating the network.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
bad=np.array([0,1,2,4,5,6,8,10,11]); good=np.array([7,3,9])
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
m=A.mean(1); var=A.var(1)
# Initial PyTorch linear-weight variance and excess incoming-weight variance
initvar=1/(3*128)
signal=np.clip((var-initvar)/(np.quantile(var,.75)-initvar),0,1)
reference=float(np.median(m[var>=np.quantile(var,.5)]))
shrink=np.where(m>reference,1-.5*signal,.5*signal)
shift=shrink*(reference-m)
bias_gain=float(np.cov(m,a,ddof=0)[0,1]/np.var(m))
Anew=A+shift[:,None]; anew=a+bias_gain*shift
G=np.zeros((12,12))
for ids in groups: G[np.ix_(ids,ids)]=.25
H=np.eye(12)-G
D=np.c_[B,b]
d=D[good].mean(0)-D[bad].mean(0)
one=np.r_[np.ones(128),0.]
generic=np.r_[np.maximum(m-reference,0),0.]
np.set_printoptions(precision=5,suppress=True,linewidth=170)
print('reference incoming mean',reference,'bias shift gain',bias_gain)
print('incoming means before quantiles',np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print('incoming means after quantiles',np.quantile(Anew.mean(1),[0,.1,.25,.5,.75,.9,1]))
print('incoming matrix edit norm',np.linalg.norm(Anew-A),'source norm',np.linalg.norm(A))
print('bias edit norm',np.linalg.norm(anew-a))
print('number of shifts above .01 magnitude',np.count_nonzero(abs(shift)>.01))
for label,Q0 in [('two_modes',np.c_[d,one]),('three_modes',np.c_[d,one,generic])]:
    Q=np.linalg.qr(Q0)[0]
    C=D-(D@Q)@Q.T
    C-=C.mean(0)
    R=H@C
    n=np.linalg.norm(R[:,:128],axis=1)
    npath=np.linalg.norm(R[:,:128]@(Anew-Anew.mean(1)[:,None]),axis=1)
    scales=np.ones(12)
    for ids in groups:
        scales[ids]=np.sqrt(np.mean(n[ids]**2))/n[ids]
    E=G@C+H@(scales[:,None]*R)
    print('\n',label)
    print('contrast row norms before scaling',n)
    print('contrast path norms',npath)
    print('scales',scales)
    print('contrast row norms after scaling',np.linalg.norm(H@E[:,:128],axis=1))
    print('class means after',E[:,:128].mean(1))
    print('class biases after',E[:,-1])
    print('fc2 edit norm',np.linalg.norm(E-D))
    print('fc2 effective weight centered path norms',np.linalg.norm(E[:,:128]@(Anew-Anew.mean(1)[:,None]),axis=1))
    print('group-mean change',np.linalg.norm(G@(E-C)))
np.savez('/work/repair_geometry.npz',reference=reference,shift=shift,bias_gain=bias_gain,signal=signal)
