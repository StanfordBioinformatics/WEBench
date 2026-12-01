# WHY: Inspect parameter changes and derive pooling/downstream weight metrics, without network execution.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from tensor_design import TensorProblem
p=TensorProblem()
D=np.asarray(W["fc2_w"],dtype=np.float64)
M=D.T@D
M=(M+np.diag(np.diag(M)))/2
M/=np.trace(M)/128
eig=np.linalg.eigvalsh(M)
print("downstream metric eigenvalue range",eig[[0,-1]])
for name in ("greedy_fixed","pair_fixed","cluster_fixed","greedy_shift","pair_shift"):
    a=np.load("/work/"+name+".npz")
    o=np.load("/work/opt_"+name+".npz")
    _,Z,t,V=p.evaluate(o["x"],variable_t=bool(o["variable"]),fixed_t=float(o["t0"]),details=True)
    print(name,"bias change norm",np.linalg.norm(a["fc1_b"]-p.fc1_b),
          "bias range",np.quantile(a["fc1_b"],[0,.5,1]),
          "zeroth scale tensor residual",np.linalg.norm(V.sum(1)-p.C@p.gamma),
          "source scale tensor norm",np.linalg.norm(p.C@p.gamma))
# Orthogonal coordinates of unit filter rows; used only for shifted-weight products.
A=np.load("/work/algebra.npz")
R=A["F"]/np.linalg.norm(A["F"],axis=1)[:,None]
basis=np.linalg.solve(p.U,R).reshape(128,128,7)
# Local filter tensor at each output row, embedded in the eight input rows.
E=[]
for row in range(8):
    e=np.zeros((128,128,8))
    for tap in range(7):
        inp=row+tap-3
        if 0<=inp<8:e[:,:,inp]=basis[:,:,tap]
    E.append(e.reshape(128,-1))
S=np.stack([E[i]@E[j].T for i in range(8) for j in range(8)])
# Relative normalization puts the pooled linear tensor on the same total scale.
local=[];pooled=[]
for m in range(1,5):
    v=p.V[m-1]
    local.append(np.einsum("ij,ij->",v.T@v,p.G**m))
    kp=sum((p.U@s@p.U.T)**m for s in S)/64
    pooled.append(np.einsum("ij,ij->",v.T@v,kp))
print("local degree 1..4 energies",local)
print("pooled weight-tensor degree 1..4 energies",pooled)
np.savez("/work/pooling_metric.npz",S=S,M=M,basis=basis)
