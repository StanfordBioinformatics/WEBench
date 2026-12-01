# WHY: Assemble the final CNN from weight-only factors, class-Gram transport, and an analytic ReLU decision head.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.linalg import eigh
S=np.load("/work/source_weights.npz")
D={k:v.copy() for k,v in np.load("/work/refined_backbone.npz").items()}
M={k:v.copy() for k,v in np.load("/work/refined_maps.npz").items()}
A=M["A4"]
# Canonicalize the nonnegative dictionary's affine-coordinate scale.
q=M["importance4"];q=q/np.mean(q)
reg=.025*np.linalg.norm(A*q[:,None])**2/A.shape[1]
u=lsq_linear(np.vstack([A*q[:,None],np.sqrt(reg)*np.eye(16)]),
             np.r_[q,np.sqrt(reg)*np.full(16,.6)],
             bounds=(.15,2.5),tol=1e-12).x
D["c4_w"]/=u[:,None,None,None]
D["c4_b"]/=u
A=A*u[None,:]
L2=M["F4"]@A
b2=M["fb"]+M["F4"]@(1-A.sum(axis=1))
print("dictionary coordinate scales",u)
print("dictionary centering-equation residual",np.linalg.norm(A.sum(axis=1)-1)/np.sqrt(96))

s1=S["share_t1"].astype(int);s2=S["share_t2"].astype(int)
def normgram(F):
    F=F-F.mean(axis=0)
    G=F@F.T
    return G/(np.trace(G)/len(G))
G1=.5*normgram(S["t1_fc2_w"])+.5*normgram(S["t1_fc2_w"]@S["t1_fc1_w"])
G2=normgram(S["t2_fc_w"][:,:96]+2.5*S["t2_fc_w"][:,96:])
def power(A,p):
    v,U=eigh((A+A.T)/2)
    return (U*np.maximum(v,1e-9)**p)@U.T
C1=G1[np.ix_(s1,s1)]+.25*np.eye(8)
C2=G2[np.ix_(s2,s2)]+.25*np.eye(8)
P2=power(C2,.5)
T=power(C2,-.5)@power(P2@C1@P2,.5)@power(C2,-.5)
# Shrink the geometric transport toward the exact supplied class correspondence.
T=.5*np.eye(8)+.5*T
R=np.zeros((10,10))
R[np.ix_(s1,s2)]=T
unshared=[i for i in range(10) if i not in s1]
conditional=G1[np.ix_(unshared,s1)]@np.linalg.inv(C1)
R[np.ix_(unshared,s2)]=conditional@T
R-=R.mean(axis=0)
L1=R@L2;b1=R@b2
print("shared transport singular values",np.linalg.svd(T,compute_uv=False))
print("transport matrix norm",np.linalg.norm(R))
print("proxy score-head norms",np.linalg.norm(L1),np.linalg.norm(L2))

f1w=np.zeros((48,16,8,8));f1b=np.zeros(48)
f2w=np.zeros((8,48));f2b=np.zeros(8)
def global_unit(i,w,b):
    f1w[i]=w[:,None,None]/64
    f1b[i]=b
for j in range(10):
    global_unit(j,L1[j],b1[j])       # positive source-1 proxy score
    global_unit(10+j,L2[j],b2[j])   # positive source-2 proxy score
tau=.22
for k,(i,j) in enumerate(zip(s1,s2)):
    global_unit(20+k,-L1[i],-b1[i])
    global_unit(28+k,L1[i]-L2[j],b1[i]-b2[j])
    f2w[k,i]+=1
    f2w[k,20+k]-=1
    f2w[k,28+k]-=1
    f2w[k,:20]-=tau/2
# Twelve units represent six absolute center-versus-border contrasts.
FM=S["t2_fc_w"][:,96:]
FM=FM-FM.mean(axis=0)
FM=(FM*M["mu4"][None,:])@A
FM1=R@FM
sal=np.linalg.norm(FM,axis=0)+np.linalg.norm(FM1,axis=0)
sel=np.argsort(sal)[-6:][::-1]
mask=np.full((8,8),-1/48.)
mask[2:6,2:6]=1/16.
for n,c in enumerate(sel):
    f1w[36+2*n,c]=mask
    f1w[37+2*n,c]=-mask
    # A conservative first-order pooling correction; both rectifiers sum to |contrast|.
    common=tau/4*(np.abs(FM1[:,c]).sum()+np.abs(FM[:,c]).sum())
    coeff=.5*(np.minimum(FM1[s1,c],FM[s2,c])-common)
    f2w[:,36+2*n]=coeff
    f2w[:,37+2*n]=coeff
D.update(f1_w=f1w.reshape(48,1024),f1_b=f1b,f2_w=f2w,f2_b=f2b)
D={k:np.asarray(v,dtype=np.float64) for k,v in D.items()}
np.savez("/work/answer.npz",**D)
np.savez("/work/final_design_details.npz",R=R,T=T,A4=A,L1=L1,b1=b1,L2=L2,b2=b2,
         contrast_channels=sel,dictionary_scales=u,tau=np.array(tau))
print("contrast channels",sel)
print("saved tensors",[(k,v.shape) for k,v in D.items()])
print("number of submitted values",sum(v.size for v in D.values()))
