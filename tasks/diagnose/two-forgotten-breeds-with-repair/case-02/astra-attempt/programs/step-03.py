# WHY: Test the weight-only alignment hypothesis using spatial decompositions and algebraic bias residuals.
import numpy as np
w=np.load("/work/weights.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0)
A=w["fc1_w"]; C=w["conv6_w"][:,:,:,0]; B=w["conv5_w"][:,:,0,:]
D=F@A
np.set_printoptions(precision=4,suppress=True,linewidth=180)
U=D@C.sum(2)
Un=U/np.linalg.norm(U,axis=1,keepdims=True)
Bs=B.sum(2); Bflat=B.reshape(128,-1)
def n(x):return np.linalg.norm(x.reshape(len(x),-1),axis=1)
print("class direction contraction, conv5 spatial offsets:")
print(np.stack([n(Un@B[:,:,i]) for i in range(7)],axis=1))
print("C6 DC norm / full norm",n(U)/n(np.einsum("jo,oik->jik",D,C)))
print("B5 DC/full norm",n(Un@Bs)/n(Un@Bflat))
print("B5 DC gain",n(Un@Bs))
print("B5 spatial residual gain",n(np.einsum("ji,ick->jck",Un,B-B.mean(2,keepdims=True))))
for name,M,b,V in [
    ("conv5",Bs,w["conv5_b"],Un),
    ("conv6",C.sum(2),w["conv6_b"],D/n(D)[:,None]),
    ("fc1",A,w["fc1_b"],F/n(F)[:,None])]:
    print("\n",name)
    left,s,right=np.linalg.svd(M,full_matrices=False)
    for ridge in [0.,.01,.1,1.,10.]:
        coef=right.T@((s/(s*s+ridge))*(left.T@b))
        res=b-M@coef
        print("ridge",ridge,"res norm",n(res[None])[0],"class residual", V@res)
    print("mean row sum class direction",V@M.mean(1))
print("class conv5 kernel common-coordinate alignment:")
for vec in [np.ones(Bflat.shape[1]),np.tile(np.ones(7),96)]:
    z=Bflat@vec
    print(Un@z)
print("conv5 row channel norm quantiles",np.quantile(n(Bflat),[0,.1,.5,.9,1]))
print("conv5 row norms correlation conv6 input norms",np.corrcoef(n(Bflat),n(C.transpose(1,0,2)))[0,1])
# Correlation of class-induced incoming kernels, not classifying any inputs.
P=Un@Bflat
print("class transformed conv5 kernel cosine:\n",P@P.T/n(P)[:,None]/n(P)[None,:])
