# WHY: Derive a regularized second-layer correction from finite-domain products of convolution weights only.
import numpy as np
from scipy.linalg import solve

S=np.load("/work/source_weights.npz")
D=np.load("/work/design_metric.npz")
v=np.load("/work/first_projection_6.npz")["weights"]
w=S["conv1_w"]
B=D["B"]; rgb=D["rgb"]
def sample(N,stride,offsets):
    ans=[]
    for off in offsets:
        A=np.zeros((len(range(0,N,stride)),N))
        for i,pos in enumerate(range(0,N,stride)):
            if 0<=pos+off<N: A[i,pos+off]=1.
        ans.append(A)
    return np.array(ans)
A1h=sample(64,2,[-1,0,1]); A1w=sample(64,2,[-2,-1,0,1,2])
A2h=sample(32,2,[-2,-1,0,1,2]); A2w=sample(32,2,[-1,0,1])
Ph=np.array([a@b for a in A2h for b in A1h])
Pw=np.array([a@b for a in A2w for b in A1w])
def gram(P,C):
    return np.einsum("aij,jk,bik->ab",P,C,P,optimize=True)/16
def order(K):
    return K.reshape(5,3,3,5,5,3,3,5).transpose(0,2,1,3,4,6,5,7).reshape(15,15,15,15)
Kyy=np.zeros((225,225)); Kyx=Kyy.copy(); Kxx=Kyy.copy()
dist=np.arange(64)[:,None]-np.arange(64)[None,:]
for ell,m in zip(D["scales"],D["mass"]):
    C=np.exp(-dist**2/(2*ell*ell))
    BC=B@C
    for K,CC in [(Kyy,BC@B.T),(Kyx,BC),(Kxx,C)]:
        K+=m*np.kron(gram(Ph,CC),gram(Pw,CC))
Kyy,Kyx,Kxx=map(order,[Kyy,Kyx,Kxx])
vf=v.reshape(32,3,15); wf=w.reshape(32,3,15)
def channel_inner(a,b):
    return np.einsum("oci,cd,odj->oij",a,rgb,b,optimize=True)
G=np.einsum("aibj,cij->cab",Kyy,channel_inner(vf,vf),optimize=True)
H=np.einsum("aibj,cij->cab",Kyx,channel_inner(vf,wf),optimize=True)
T=np.einsum("aibj,cij->cab",Kxx,channel_inner(wf,wf),optimize=True)
# Include the shared first-layer bias in the affine-kernel metric.
mh=A2h.sum(-1); mw=A2w.sum(-1)
bias_gram=np.kron(mh@mh.T/16,mw@mw.T/16)
for K in [G,H,T]:
    K+=S["conv1_b"][:,None,None]**2*bias_gram[None,:,:]
h_masks=[np.ones(5),np.array([0.,0.,1.,1.,1.]),np.array([1.,1.,1.,1.,0.])]
w_masks=[np.ones(3),np.array([0.,1.,1.])]
Q2=np.array([np.outer(a,b).ravel() for a in h_masks for b in w_masks])
w2=S["conv2_w"].reshape(64,32,15)
v2=np.empty_like(w2)
lam=3.0
for c in range(32):
    diag=np.diag(np.diag(G[c]))
    GG=G[c]+lam*diag
    HH=H[c]+lam*diag
    M=solve(GG,HH,assume_a="pos")
    GI=solve(GG,Q2.T,assume_a="pos")
    U=GI@np.linalg.inv(Q2@GI)
    M+=U@(Q2-Q2@M)
    v2[:,c,:]=w2[:,c,:]@M.T

def met(a,K,b):
    return np.einsum("oci,cij,ocj->",a,K,b,optimize=True)
target=met(w2,T,w2)
for label,a in [("unchanged second layer",w2),("corrected second layer",v2)]:
    aa=met(a,G,a); cross=met(a,H,w2)
    print(label,"path-kernel relative squared error",(target+aa-2*cross)/target,
          "path-kernel norm ratio",np.sqrt(aa/target))
print("Relative conv2 parameter change:",np.linalg.norm(v2-w2)/np.linalg.norm(w2))
print("Maximum conv2 constraint error:",abs((v2-w2)@Q2.T).max())
print("Maximum absolute conv2 weight:",abs(v2).max())
np.savez("/work/second_projection.npz",weights=v2.reshape(S["conv2_w"].shape),
         G=G,H=H,T=T,Q=Q2,lambda_anchor=np.array(lam))
candidate={name:S[name].copy() for name in S.files}
candidate["conv1_w"]=v.astype(np.float64)
candidate["conv2_w"]=v2.reshape(S["conv2_w"].shape).astype(np.float64)
np.savez("/work/analytic_candidate.npz",**candidate)
