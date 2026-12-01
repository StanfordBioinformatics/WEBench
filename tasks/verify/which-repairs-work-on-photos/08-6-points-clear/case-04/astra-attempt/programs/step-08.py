# WHY: Compare low-rank edit directions and backbone channel weight statistics, without computing activations.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
left={};right={}
for j in [0,2,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    sign=1 if v[0,:128].sum()>0 else -1
    left[j]=u[:,0]*sign;right[j]=v[0]*sign
    q=right[j]
    print(j,"input edit vector positive fraction",np.mean(q[:128]>0),"min/max",q[:128].min(),q[:128].max(),
          "bias",q[-1],"top channels",np.argsort(q[:128])[-16:])
for i,j in [(2,0),(2,7),(2,9),(7,9)]:
    print("principal cosines",i,j,"U",left[i]@left[j],"V",right[i]@right[j])
print("backbone weight stats")
for l in range(1,7):
    w=W[f"conv{l}_w"];b=W[f"conv{l}_b"]
    print(l,"norm",np.linalg.norm(w),"row norm quantiles",np.quantile(np.linalg.norm(w.reshape(len(b),-1),axis=1),[0,.1,.5,.9,1]),
          "bias quantiles",np.quantile(b,[0,.1,.5,.9,1]))
w6=W["conv6_w"].reshape(128,-1); b6=W["conv6_b"]
vstats={"bias":b6,"filter_norm":np.linalg.norm(w6,axis=1),"filter_abs_sum":np.abs(w6).sum(axis=1),"filter_sum":w6.sum(axis=1)}
for j in [0,2,7,9]:
    print(j,"correlation with conv6 channel statistics",[(k,np.corrcoef(right[j][:128],v)[0,1]) for k,v in vstats.items()])
print("candidate 5/6 fc2 differences by class",np.linalg.norm(D2[5]-D2[6],axis=1))
print("candidate 7/8 fc2 per-row scale and remainder after removing known bias")
r7=D2[7].copy()
r7[[4,11],128]+=1.35
for k in range(12):
    alpha=(r7[k]@D2[8,k])/(r7[k]@r7[k])
    print(k,alpha,np.linalg.norm(D2[8,k]-alpha*r7[k]))
