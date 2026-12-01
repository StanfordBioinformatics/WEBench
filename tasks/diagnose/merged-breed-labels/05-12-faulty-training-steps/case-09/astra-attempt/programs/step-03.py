# WHY: Rank relabellings using only head-weight statistics and analytically specified update directions.
import numpy as np, itertools
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; a=z["fc1_b"]; b=z["fc2_b"]
r=A.mean(1)
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
Bc=B-B.mean(0)
beta=np.linalg.lstsq(np.column_stack([np.ones(128), Bc.T]),r,rcond=None)[0]
print("fc1 rowmean projection coefficients:", np.round(beta,5))
for response in [r,a, np.linalg.norm(A,axis=1), np.std(A,axis=1)]:
    print("weight projection:",np.round(np.linalg.lstsq(np.column_stack([np.ones(128),Bc.T]),response,rcond=None)[0],5))
# Nuisance descriptors summarize neuron utilization/strength from weights, not activations.
X=np.column_stack([np.ones(128), a, np.std(A,axis=1), B.mean(0),
                  np.linalg.norm(Bc,axis=0), B.max(0)])
res=r-X@np.linalg.lstsq(X,r,rcond=None)[0]
print("rowmean raw and adjusted sd:",r.std(),res.std())
print("adjusted projection:",np.round(np.linalg.lstsq(np.column_stack([np.ones(128), Bc.T]),res,rcond=None)[0],5))
print("candidate directions:")
rows=[]
for choices in itertools.product(*[[-1]+g for g in groups]):
    if choices==(-1,-1,-1):continue
    d=np.zeros(128)
    shifts=np.zeros(12)
    for gr,t in zip(groups,choices):
        if t>=0:
            d+=4*B[t]-B[gr].sum(0)
            shifts[gr]=-1
            shifts[t]=1
    cs=[]
    for v in [d,np.sign(d),np.tanh(d/.15)]:
        cs.append(np.corrcoef(v,r)[0,1])
        cs.append(np.corrcoef(v,res)[0,1])
    rows.append((choices,cs))
for k,name in enumerate(["raw linear","adjusted linear","raw sign","adjusted sign","raw tanh","adjusted tanh"]):
    print(name)
    for ch,cs in sorted(rows,key=lambda q:q[1][k],reverse=True)[:10]:
        print(ch,round(cs[k],4))
print("output quantiles")
print(np.round(np.quantile(B,[.5,.6,.7,.8,.85,.9,.95,.975,.99,1],axis=1).T,5))
np.savez("/work/head_stats.npz",r=r,res=res)
