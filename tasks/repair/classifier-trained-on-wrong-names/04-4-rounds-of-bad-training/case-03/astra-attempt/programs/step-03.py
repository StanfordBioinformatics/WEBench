# WHY: Analyze weight-space projections and correlations to locate possible low-rank damage in both head layers.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
T=[0,8,11]; L=[1,2,3,4,5,6,7,9,10]
groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
v=B[:,:128].mean(0)
d=B[T,:128].mean(0)-B[L,:128].mean(0)
t=B[T,:128].mean(0)
print("v,d,t mean/std/norm:",[(z.mean(),z.std(),np.linalg.norm(z)) for z in [v,d,t]])
print("v,d,t corr:\n",np.corrcoef([v,d,t]))
print("d on v, slope/intercept",np.linalg.lstsq(np.column_stack((v,np.ones(128))),d,rcond=None)[0])
for name,z in [("mean",v),("contrast",d),("recipient",t)]:
    r=z@A/np.linalg.norm(z)
    print(name,"projection onto fc1: norm / mean / positive fraction / bias",np.linalg.norm(r),r[:128].mean(),np.mean(r[:128]>0),r[-1])
    print("projection quantiles",np.quantile(r[:128],[0,.1,.25,.5,.75,.9,1]))
    print("correlation with conv6_bias,conv6_filter_norm,attn_q",[
        np.corrcoef(r[:128],w)[0,1] for w in [W["conv6_b"],np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),W["attn_q"]]])
print("fc6 bias quantiles",np.quantile(W["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc6 norm quantiles",np.quantile(np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),[0,.1,.25,.5,.75,.9,1]))
Bc=B[:,:128]-B[:,:128].mean(0)
for G in groups:
    print("group",G)
    for k in G:
        c=np.zeros(12);c[G]=-1/4;c[k]+=1
        q=c@Bc
        p=q@A
        print(k,"readout norm",np.linalg.norm(q),"fc1 projection norm",np.linalg.norm(p),"projection mean",p[:128].mean(),"fc1 amplification",np.linalg.norm(p)/np.linalg.norm(q))
u,s,vt=np.linalg.svd(A,full_matrices=False)
print("fc1 leading singular values",s[:15])
print("fc2 readout projections on top fc1 left singular vectors:\n",B[:,:128]@u[:,:12])
print("constant direction projections",u[:,:12].T@(A[:,:128].mean(1)))
print("fc1 left singular projections of v,d,t",np.array([u[:,:12].T@z for z in [v,d,t]]))
print("fc1 right leading singular vector means",vt[:12,:128].mean(1))
print("fc1 right leading singular vector positive fractions",(vt[:12,:128]>0).mean(1))
