# WHY: Recover centering constants from weight/bias identities, accounting for zero padding.
# The constrained least-squares objective contains only supplied weights and biases.
import numpy as np
from scipy.optimize import lsq_linear, minimize
W=np.load("/work/source_weights.npz")

def expand4():
    K=np.zeros((96,96,3,3))
    for g in range(4):
        K[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
    return K

def avgkernel(K,n,step=1,dilation=1):
    kh,kw=K.shape[-2:]
    ys=np.arange((n+step-1)//step)*step
    fy=np.array([np.mean((ys+dilation*(i-kh//2)>=0)&(ys+dilation*(i-kh//2)<n)) for i in range(kh)])
    fx=np.array([np.mean((ys+dilation*(i-kw//2)>=0)&(ys+dilation*(i-kw//2)<n)) for i in range(kw)])
    return np.einsum("oiyx,y,x->oi",K,fy,fx)

M={}
for i,n,st,di in [(1,64,2,1),(2,32,2,1),(3,16,1,2),(4,8,1,1),(5,8,1,1),(6,8,1,1)]:
    M[i]=avgkernel(expand4() if i==4 else W[f"conv{i}_w"],n,st,di)

Q=np.column_stack([M[1],-np.ones(32)])
sol=np.linalg.lstsq(Q,-W["conv1_b"],rcond=None)[0]
m0=sol[:3]
print("input centering from first-layer bias span",m0,"common beta",sol[3],
      "residual RMS",np.sqrt(np.mean((Q@sol+W["conv1_b"])**2)))

# Joint centering problem. Residual block output >= its affine preactivation.
sizes=[32,64,96,96,128]
cuts=np.cumsum([0]+sizes)
Q=np.zeros((sum([64,96,96,128,128]),sum(sizes)))
t=np.zeros(Q.shape[0])
off=0
for j,i in enumerate(range(2,7)):
    n=M[i].shape[0]
    Q[off:off+n,cuts[j]:cuts[j+1]]=M[i]
    t[off:off+n]=-W[f"conv{i}_b"]-.04
    off+=n
prior=np.concatenate([np.full(s,v) for s,v in zip(sizes,[.3,.25,.65,.75,.33])])
reg=np.concatenate([np.full(sizes[j],.08*np.mean(np.sum(M[j+2]**2,axis=0))) for j in range(5)])
H=Q.T@Q+np.diag(reg)
rhs=Q.T@t+reg*prior
x0=lsq_linear(np.concatenate([Q,np.diag(np.sqrt(reg))]),
              np.concatenate([t,np.sqrt(reg)*prior]),bounds=(.025,2.5)).x
B=np.zeros((96,sum(sizes)))
B[:,cuts[3]:cuts[4]]=np.eye(96)
B[:,cuts[2]:cuts[3]]=-(np.eye(96)+M[4])
b=W["conv4_b"]
res=minimize(lambda x:.5*x@H@x-rhs@x,x0,
             jac=lambda x:H@x-rhs,method="SLSQP",
             bounds=[(.025,2.5)]*len(x0),
             constraints=[{"type":"ineq","fun":lambda x:B@x-b,
                           "jac":lambda x:B}],
             options={"maxiter":300,"ftol":1e-10})
print("joint solver",res.success,res.message)
save={"m0":m0}
for j,i in enumerate(range(1,6)):
    m=res.x[cuts[j]:cuts[j+1]]
    save[f"m{i}"]=m
    print("m",i,"range/mean",np.round([m.min(),m.mean(),m.max()],3))
    if i+1<=6:
        beta=M[i+1]@m+W[f"conv{i+1}_b"]
        print("next BN centering residual mean/RMS",np.round([beta.mean(),np.sqrt(np.mean(beta*beta))],3))
for i in range(1,7):
    save[f"M{i}"]=M[i]
save["beta1"]=M[1]@m0+W["conv1_b"]
for i in range(2,7):
    save[f"beta{i}"]=M[i]@save[f"m{i-1}"]+W[f"conv{i}_b"]
np.savez("/work/weight_centering.npz",**save)
