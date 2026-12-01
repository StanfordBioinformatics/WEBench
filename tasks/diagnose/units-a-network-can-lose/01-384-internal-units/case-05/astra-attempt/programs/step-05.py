# WHY: Identify algebraic cancellation candidates and informative global bounds without executing the network.
import numpy as np
z=np.load("/work/source_weights.npz"); r=np.load("/work/reduced.npz"); q=np.load("/work/lp_bounds.npz")
C=z["W2"]; gi,scale=r["gi"],r["scale"]; G,D=r["G"],r["D"]
keep=np.ones(192,bool); keep[[83,182]]=False
print("sparse columns",sorted([(int(np.count_nonzero(C[keep,i])),i) for i in range(192)])[:25])
cand=[]
for i in range(192):
    for j in range(i+1,192):
        if gi[i]==gi[j] and scale[i]*scale[j]>0:
            delta=C[:,i]*abs(scale[i])+C[:,j]*abs(scale[j])
            nz=np.flatnonzero((delta!=0)&keep)
            cand.append((len(nz),i,j,nz.tolist()))
print("same-activation pair cancellation supports")
for t in sorted(cand): print(t)
print("lower upper bounds and effective coefficient signs")
for j in range(192):
    print(j,round(q["LB"][j],3),round(q["UB"][j],3),
          int(np.sum(G[j]>0)),int(np.sum(G[j]<0)))
print("singleton-group first affine rows")
for i in range(192):
    if np.sum(gi==gi[i])==1: print(i,z["W1"][i].tolist(),z["b1"][i])
