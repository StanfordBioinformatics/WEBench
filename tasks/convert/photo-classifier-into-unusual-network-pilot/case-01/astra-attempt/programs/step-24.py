# WHY: Build the algebraic ReLU-split candidate from source weights and the
# constrained kernel factorization. No EXECUTE results are read.
import numpy as np
S=np.load("/work/source_weights.npz")
F=np.load("/work/pool_fusion.npz")
L=np.load("/work/linear_split_optimized.npz")
Babs=np.load("/work/absolute_branch_kernel.npy")
old=np.load("/work/answer.npz")
T={k:np.zeros_like(old[k],dtype=np.float64) for k in old.files}
P=F["P4hat"]; M=F["Mhat"]
C=L["C"];D=L["D"]
d=S["head"][:,1]-S["head"][:,0]
db=float(S["bias"][1]-S["bias"][0])

# First stage transports all eight pooled affine source filters linearly.
u,s,v=np.linalg.svd(M,full_matrices=False)
H=v[:8]*np.sqrt(s[:8,None])
V=(u[:,:8]*np.sqrt(s[:8])).reshape(8,6,8).transpose(0,2,1)
hs=.25/np.sum(abs(H),axis=1)
Z1=abs(P).sum((1,2,3))+abs(S["b1"])
e2=1e-8/max(Z1)
T["b1"][:]=1
for m in range(8):
    T["w1"][m,:,0,:6]=H[m].reshape(3,6)*hs[m]
for i in range(8):
    for m in range(8):
        T["w2"][i,m,:6,0]=-e2*V[i,m]/hs[m]
T["b2"][:]=e2*S["b1"]
for i in range(8):
    T["w3"][i,0,1,1]=1/e2
T["b3"][:]=Z1+1
U1=Z1+e2*Z1**2
s4=1e-4/max(U1)
for i in range(8):
    T["w4"][i,7-i,0,0]=s4
T["b4"][:8]=-s4*T["b3"]

# Eight channels for |z|, four for the factorized linear convolutional contribution.
sa=.25/U1
linear_bound=np.einsum("jiyx,i->j",abs(C),U1)
sl=.25/linear_bound
for i in range(8):
    T["w5a"][i,i,2,2]=sa[i]/s4
for j in range(4):
    T["w5a"][8+j,:8]=C[j]*sl[j]/s4
T["b5b"][:]=1
for j in range(12):
    T["w6"][j,j,1,1]=1
T["b6"][:8]=2
T["b6"][8:]=1
# Twice tri(z+2) gives -|z|, whereas twice tri(z+1) gives z,
# on the certified transport interval.

Ybound=.5*np.einsum("oiyx,i->o",abs(Babs),U1)
Ybound+=.5*np.einsum("ojyx,j->o",abs(D),linear_bound)
Ybound+=abs(S["b2"])
e8=1e-8/max(Ybound)
for o in range(12):
    T["w8"][o,:8]=-.5*e8*Babs[o]/sa[:,None,None]
    T["w8"][o,8:]=.5*e8*D[o]/sl[:,None,None]
T["b8"][:12]=e8*S["b2"]
T["b8"][12]=np.pi
vbound=Ybound+e8*Ybound**2

# Exact zero-anchored second rectification and shifted-mean cancellation.
influence=abs(d)*np.linalg.norm(S["w2"].reshape(12,-1),axis=1)
pos=np.flatnonzero(d>0);neg=np.flatnonzero(d<0)
dup=[int(pos[np.argmax(influence[pos])]),int(neg[np.argmax(influence[neg])])]
sources=list(range(12))+dup
shifts=[-1 if i%2==0 else 1 for i in range(12)]
coeff=d.copy()
for i in dup:coeff[i]/=2
coeff=list(coeff)
for i in dup:
    shifts.append(-shifts[i]);coeff.append(float(d[i]/2))
coeff=np.asarray(coeff)
gc={s:np.zeros(12) for s in [-1,1]}
for i,s,c in zip(sources,shifts,coeff):gc[s][i]+=c
bs={s:float(np.dot(abs(gc[s]),vbound)+1) for s in [-1,1]}
e9=1e-12/(1+max(vbound)+max(bs.values())+
          max(np.dot(abs(gc[s]),vbound) for s in [-1,1]))
for j,(i,s,c) in enumerate(zip(sources,shifts,coeff)):
    T["w9"][j,i,1+s,1]=e9/e8
    T["w10"][j]=np.array([-c,c])/(2*e9)
for j,s in enumerate([-1,1],start=14):
    T["w9"][j,:12,1+s,1]=e9*gc[s]/e8
    T["w9"][j,12,1+s,1]=-e9*bs[s]/np.pi
    T["w10"][j]=np.array([1.,-1.])/(2*e9)
score_bias=db+.75*sum(bs.values())
T["b10"][:]=[-score_bias/2,score_bias/2]

np.savez("/work/algebraic_candidate.npz",**T)
np.savez("/work/algebraic_analysis.npz",
         Z1=Z1,U1=U1,linear_bound=linear_bound,Ybound=Ybound,
         e2=e2,e8=e8,e9=e9,s4=s4,sa=sa,sl=sl,
         sources=np.array(sources),shifts=np.array(shifts),coefficients=coeff,
         shift_bounds=np.array([bs[-1],bs[1]]),
         vbound=vbound,score_bias=score_bias)
print("first snake argument bound",e2*max(Z1))
print("first absolute-value lower bound",np.min(T["b3"]-Z1))
print("sine argument bound",s4*max(U1))
print("triangle input bounds",max(sa*U1),max(sl*linear_bound))
print("last snake argument bound",e8*max(Ybound))
print("auxiliary negativity margins",[bs[s]-np.dot(abs(gc[s]),vbound) for s in [-1,1]])
print("parameters",sum(x.size for x in T.values()))
print("all finite float64",all(x.dtype==np.float64 and np.isfinite(x).all() for x in T.values()))
