# WHY: Compare group-specific weight moments and bias drift against unaffected contrasts, without evaluating any inputs.
import numpy as np
D=np.load("/work/original.npz"); G=np.load("/work/geometry.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
Q=G["Q"]; d=G["d"]; groups=G["groups"]; T=[1,3,7]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
m=A.mean(1); mc=m-m.mean()
q=B.mean(0); qc=q-q.mean()
print("Per group: mean contrast, coefficient on q, coefficient on Amean, correlation with each")
for g,t in zip(groups,T):
    ss=[j for j in g if j!=t]
    c=B[t]-B[ss].mean(0); cc=c-c.mean()
    print(g, c.mean(),(cc@qc)/(qc@qc),(cc@mc)/(mc@mc),
          np.corrcoef(cc,qc)[0,1],np.corrcoef(cc,mc)[0,1])
for fn in ["moment_repair","common_moment_repair"]:
    R=np.load("/work/"+fn+".npz")
    Br=R["B"]; Ar=R["A"]; ar=R["a"]
    dr=Br[T].mean(0)-Br[[0,2,4,5,6,8,9,10,11]].mean(0)
    print(fn)
    print("bias drift coefficient",(dr@(a-a.mean()))/(dr@dr))
    print("bias contrast correlation before/after",
          np.corrcoef(a,dr)[0,1],np.corrcoef(ar,dr)[0,1])
    print("corr contrast/A row norm before/after",
          np.corrcoef(np.linalg.norm(A,axis=1),dr)[0,1],
          np.corrcoef(np.linalg.norm(Ar,axis=1),dr)[0,1])
    print("Contrast correlation with all-class weight mean",np.corrcoef(dr,q)[0,1])
    print("B group contrast mean and std")
    for g,t in zip(groups,T):
        cr=Br[t]-Br[[j for j in g if j!=t]].mean(0)
        print(cr.mean(),cr.std())
print("Reference mean squared coordinate means",np.mean((Q[[4,5,7,8,10,11]]@B).mean(1)**2))
print("fc1 bias mean/std",a.mean(),a.std())
