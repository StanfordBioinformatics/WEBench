# WHY: Analyze an algebraic, DC-preserving norm correction entirely in weight
# space, and inspect downstream weight couplings without evaluating the network.
import numpy as np
w=np.asarray(W["conv1_w"],float).reshape(32,3,15)
a=np.load("/work/metric_analysis.npz")
t=a["parameters"]; P=a["projection"]
xy=np.array([[-1,0],[0,0],[1,0]])
dist=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
S=np.exp(-(dist/np.exp(t[0]))**t[1])
C=t[2]*np.ones((3,3))+(1-t[2])*np.eye(3)
Q=np.exp(t[3])*np.kron(C,S)
q=np.einsum("ocp,tp->oct",w,P)
dc=w.sum(2)
v=np.linalg.solve(S,np.ones(3));v/=v.sum()
base=dc[:,:,None]*v
ac=q-base
eb=np.einsum("oi,ij,oj->o",base.reshape(32,9),Q,base.reshape(32,9))
ea=np.einsum("oi,ij,oj->o",ac.reshape(32,9),Q,ac.reshape(32,9))
es=a["source_norm2"]
gain=np.sqrt(np.maximum(es-eb,0)/np.maximum(ea,1e-12))
print("Target minimum-energy DC spatial weights",v)
print("columns: source norm, projected norm, DC norm, AC gain")
print(np.round(np.stack([np.sqrt(es),np.sqrt(a["projected_norm2"]),
                         np.sqrt(eb),gain],1),3))
print("RGB-summed projected kernels")
print(np.round(q.sum(1),3))
print("RGB-summed norm-corrected kernels")
gain=np.where(es>=eb,gain,1.)
qc=base+gain[:,None,None]*ac
print(np.round(qc.sum(1),3))
v2=np.asarray(W["conv2_w"],float).transpose(1,0,2,3).reshape(32,-1)
v2/=np.linalg.norm(v2,axis=1,keepdims=True)
inds=[0,7,8,10,11,14,18,20,22,30,31]
print("conv2 incoming cosine similarities, channels",inds)
print(np.round((v2@v2.T)[np.ix_(inds,inds)],2))
np.savez("/work/projection_analysis.npz",projected=q,dc_base=base,ac=ac,
         gain=gain,metric=Q)
