# WHY: Analyze attention-query/head alignment and query-weighted path geometry, using only supplied parameters.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=170)
W=np.load("/work/source_weights.npz")
A=W["fc2_w"]-W["fc2_w"].mean(0)
H=A@W["fc1_w"];q=W["attn_q"]
print("query cosine with head directions",H@q/(np.linalg.norm(H,axis=1)*np.linalg.norm(q)))
print("query quantiles",np.quantile(q,[0,.1,.25,.5,.75,.9,1]))
def matrix(l):
    z=W[f"conv{l}_w"].sum((2,3))
    if l==4:
        t=np.eye(96)
        for g in range(4):t[g*24:(g+1)*24,g*24:(g+1)*24]+=z[g*24:(g+1)*24]
        z=t
    return z
K=W["conv1_w"];dc=K.sum((2,3));lum=K.sum(1)
desc=np.c_[dc[:,0]-dc[:,2],dc[:,1]-(dc[:,0]+dc[:,2])/2,dc.sum(1),
           np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)]
saved={}
for mode in ["positive","exp1","exp2","exp4","negative","absolute"]:
    if mode=="positive":s=np.maximum(q,0)
    elif mode=="negative":s=np.maximum(-q,0)
    elif mode=="absolute":s=np.abs(q)
    else:s=np.exp(int(mode[-1])*(q-q.mean())/q.std())
    t=H*s
    for l in [6,5,4,3,2]:
        z=matrix(l)
        z-=z.mean(1,keepdims=True)
        t=t@z
    t/=np.linalg.norm(t,axis=1,keepdims=True)
    saved[mode]=t
    print(mode,"[warm green bright texture]\n",t@(desc/np.linalg.norm(desc,axis=0)))
np.savez("/work/query_paths.npz",**saved)
