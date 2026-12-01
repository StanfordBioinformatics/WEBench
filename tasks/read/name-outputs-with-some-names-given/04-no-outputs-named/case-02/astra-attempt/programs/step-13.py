# WHY: Back-project pairwise differences of classifier rows and compare
# their static color, texture, and spatial descriptors.
import numpy as np,sys
from scipy.special import ndtr
sys.path.insert(0,"/work")
from reverse_ops import reverse
np.set_printoptions(precision=3,suppress=True)
C=W["conv1_w"].sum((2,3))
gate=ndtr(W["conv1_b"]/np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1))
desc=np.load("/work/second_filter_motifs.npz")["desc"]
out={}
for u,v in [(0,9),(3,7),(6,11),(5,8),(1,4),(5,10),(8,10)]:
    d=(W["fc2_w"][u]-W["fc2_w"][v])@W["fc1_w"]
    H=np.maximum(np.stack((d,-d)),0)
    R=reverse(W,H,contrast=False)
    tag=f"{u}_{v}"
    for k,x in R.items(): out[tag+"_"+k]=x
    Q=R["l2"].mean((2,3))
    Q/=np.linalg.norm(Q,axis=1,keepdims=True)
    rgb=(Q*gate)@C
    col=rgb@np.array([[1/3,1,-.5],[1/3,0,1],[1/3,-1,-.5]])
    A=np.maximum(R["l3"],0).mean((2,3)); A/=A.sum(1,keepdims=True)
    tex=A@desc
    A=np.maximum(R["l4"],0).sum(1); A/=A.sum((1,2),keepdims=True)
    y,x=np.mgrid[:A.shape[1],:A.shape[2]]
    cy=(A*y).sum((1,2)); cx=(A*x).sum((1,2))
    sy=np.sqrt((A*(y-cy[:,None,None])**2).sum((1,2)))
    sx=np.sqrt((A*(x-cx[:,None,None])**2).sum((1,2)))
    print((u,v),"color [light,warm,green]",col.round(3),
          "\n  texture [fine,vertical,broad,warm,light,localized]",tex.round(3),
          "\n  extent [width,height]",np.stack((sx,sy),1).round(3))
np.savez_compressed("/work/pair_motifs.npz",**out)
