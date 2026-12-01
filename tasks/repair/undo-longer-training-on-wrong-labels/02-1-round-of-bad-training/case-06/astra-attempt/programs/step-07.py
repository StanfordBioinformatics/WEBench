# WHY: Assess an analytic reverse-gradient operator built from head weights and the mislabel matrix, using only adjacent-layer weight Gram discrepancies.
import numpy as np
from scipy.optimize import minimize
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; T=D["conv6_w"].reshape(128,-1)
M=D["mislabel_matrix"]; n=128; one=np.ones(n)
P=np.eye(n)-np.ones((n,n))/n
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
v=(vs[0]+vs[1])/np.sqrt(2)
q=v@B; qc=q-q.mean()
B0=B.copy()
for x in vs:
    B0-=np.outer(x,np.full(n,(x@B).mean()))
B0-=B0.mean(0,keepdims=True)
G=B0.T@(M.T-np.eye(12))@B0
mask=~np.eye(n,dtype=bool)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,t in [
    ("raw",T),("normed",T/np.linalg.norm(T,axis=1,keepdims=True)),
    ("spatial",D["conv6_w"].sum((2,3)))]:
    K=t@t.T
    X=np.column_stack([np.ones(mask.sum()),K[mask]])
    Xpinv=np.linalg.pinv(X)
    def obj(theta,ret=False):
        alpha,beta=theta
        Z=A-alpha*np.outer(qc,one)-beta*(G@A@P)
        gram=Z.T@Z
        coef=Xpinv@gram[mask]
        res=gram[mask]-X@coef
        return (np.mean(res**2),coef,np.linalg.norm(Z-A)) if ret else np.mean(res**2)
    opt=minimize(obj,[.18,.1],method="L-BFGS-B",bounds=[(0,.4),(-.5,1)],
                 options={"ftol":1e-15,"gtol":1e-10})
    print(name,"best alpha beta",opt.x,"loss/nuisance/editnorm",obj(opt.x,True))
    print("at alpha .18",[(beta,obj([.18,beta],True)) for beta in [-.2,0,.1,.2,.4,.6]])
print("G singular vals",np.linalg.svd(G,compute_uv=False)[:8])
print("G@A@P Fro norm",np.linalg.norm(G@A@P))
print("A norm",np.linalg.norm(A))
