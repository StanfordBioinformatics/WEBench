# WHY: Separate residual outgoing-weight variation from specialization predicted by fc1, then compare donor- and recipient-specific couplings to fc1 common shifts.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=2,suppress=True,linewidth=180)
F=W['fc2_w']; H=W['fc1_w']; fc=F-F.mean(1,keepdims=True)
Q=H-H.mean(1,keepdims=True); Q-=Q.mean(0)
U,S,Vh=np.linalg.svd(Q,full_matrices=False)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; ws=[1,9,8]
dslist=[[c for c in g if c!=w] for g,w in zip(groups,ws)]
def ls(X,y):
    b=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@b
    inv=np.linalg.pinv(X); e=np.sqrt(np.sum(inv**2,1)*np.sum(r*r)/(len(r)-X.shape[1]))
    return b,e
for rank in [6,10,14]:
    u=U[:,:rank]
    pred=(fc@u)@u.T; res=fc-pred
    pred-=pred.mean(0)
    for temp in [.025,.05,.09]:
        s=softmax(pred/temp,axis=0)
        z=[]; z2=[]
        for ds,w in zip(dslist,ws):
            # residual weight of recipient on donor-preferring vs own units
            z.extend([s[ds].sum(0)*res[w],s[w]*res[w],(s[ds]*res[ds]).sum(0)])
            z2.extend([(s[ds]*(res[w]-res[ds])).sum(0),s[w]*(res[w]-res[ds].mean(0))])
        print("rank/temp",rank,temp)
        for zz in [z,z2]:
            z_=np.array(zz).T
            X=np.column_stack([np.ones(128),u,res.T,z_/z_.std(0)])
            b,e=ls(X,H.mean(1)*1000)
            print("conditional effects",np.round(b[-len(zz):].reshape(3,-1),1).T,"t",np.round((b/e)[-len(zz):].reshape(3,-1),1).T)
