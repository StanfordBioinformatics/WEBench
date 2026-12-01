# WHY: Build the complete candidate using parameter-tensor matching and a fixed
# algebraic decomposition of the last two ReLU stages. No network is run.
import sys
from pathlib import Path
sys.path.insert(0,"/work")
from weight_design import *

addition=r'''
def tensor_transfer(A,C,M,R0,signed=False,ridge=.05):
    # Least squares in the direct sum of constant, vector, and outer-product
    # parameter tensors. These are weight tensors, not activation observations.
    n=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",A,M,A),1e-20))
    U=A/n[:,None]
    OC=U@M@C.T
    CC=C@M@C.T
    if signed:
        Koc=2/3+OC**2/3
        Kcc=2/3+CC**2/3
    else:
        Koc=1/3+OC/2+OC**2/6
        Kcc=1/3+CC/2+CC**2/6
    R=np.linalg.solve(Kcc+ridge*np.eye(len(C)),
                      (n[:,None]*Koc+ridge*R0).T).T
    def loss(B):
        return np.sum(n*n-2*np.sum(B*(n[:,None]*Koc),axis=1)
                      +np.einsum("ij,jk,ik->i",B,Kcc,B))
    print("parameter-tensor transfer loss",round(float(loss(R0)),5),
          "->",round(float(loss(R)),5),
          "negative coefficient fraction",round(float(np.mean(R<0)),3))
    return R

def compressed(A,M,k,sal,seed,signed=False,restarts=16):
    C,R0=merge(A,M,k,sal,signed=signed,seed=seed,restarts=restarts)
    return C,tensor_transfer(A,C,M,R0,signed=signed)
'''
with open("/work/weight_design.py","a") as f:
    f.write(addition)
exec(addition)

z=np.load("/work/source_weights.npz")
S=z["subset"].astype(int)
H=z["fc2_w"][S].copy(); H-=H.mean(axis=0)
salh=normalize(np.sum(H*H,axis=0))
s6=normalize((z["fc1_w"]**2).T@salh)
s5=normalize(np.sum(z["conv6_w"]**2,axis=(2,3)).T@s6)
s4=normalize(np.sum(z["conv5_w"]**2,axis=(2,3)).T@s5)
W4=np.zeros((96,96,3,3))
for g in range(4):
    W4[24*g:24*(g+1),24*g:24*(g+1)]=z["conv4_w"][24*g:24*(g+1)]
s3=normalize(s4+np.sum(W4*W4,axis=(2,3)).T@s4)
s2=normalize(np.sum(z["conv3_w"]**2,axis=(2,3)).T@s3)
s1=normalize(np.sum(z["conv2_w"]**2,axis=(2,3)).T@s2)
p3=grid(3,-1)
old1=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
a1=project_support(z["conv1_w"].reshape(32,3,15),old1,p3,.8)
M1=affine_metric(.2*np.eye(3)+.8*np.ones((3,3)),p3,.8)
C1,R1=compressed(rows(a1,z["conv1_b"]),M1,16,s1,11)
G1=gram_channels(C1,M1)

w2=np.einsum("oihw,ij->ojhw",z["conv2_w"],R1)
old2=np.array([(y,x) for y in [-2,-1,0,1,2] for x in [-1,0,1]])
a2=project_support(w2.reshape(64,16,15),old2,p3,.65)
M2=affine_metric(G1,p3,.65)
C2,R2=compressed(rows(a2,z["conv2_b"]),M2,32,s2,101)
G2=gram_channels(C2,M2)

p6=grid(6,-2)
st=np.zeros((4,96,64,6,6))
for t,(sy,sx) in enumerate([(0,0),(0,1),(1,0),(1,1)]):
    for iy,y in enumerate([-2,0,2]):
        for ix,x in enumerate([-2,0,2]):
            st[t,:,:,y+sy+2,x+sx+2]=z["conv3_w"][:,:,iy,ix]
av=st.mean(0).reshape(96,64,36)
Cs=spatial_metric(p6,.6)
gaps=[]
for t in range(4):
    delta=st[t].reshape(96,64,36)-av
    gaps.append(np.sqrt(np.maximum(np.einsum("oip,pq,oiq->o",delta,Cs,delta),0)))
pool_offset=.5*np.max(gaps,axis=0)
a3=project_support(np.einsum("oip,ij->ojp",av,R2),p6,p3,.6)
M3=affine_metric(G2,p3,.6)
C3,R3=compressed(rows(a3,z["conv3_b"]+pool_offset),M3,48,s3,201)
G3=gram_channels(C3,M3)

# Reuse the previously specified, original-weight residual envelope and
# padding-aware spatial contraction. Neither depends on channel merging.
old=np.load("/work/design_state.npz")
D5=old["D5"]; b5=old["b5"]; P=old["P"]
M5=affine_metric(G3)
C5,R5=compressed(rows(D5@R3,b5),M5,16,s5,301,restarts=32)
G5=gram_channels(C5,M5)

# Form conv6's spatial pooling operator directly from its convolution weights.
# Q[o,i,y,x] is a coefficient tensor, not a network activation.
W6=z["conv6_w"][:,:,:,0]
Q=np.zeros((128,128,8,8))
locals6=[]
for y in range(8):
    local=np.zeros((128,128,8))
    for k,dy in enumerate(range(-3,4)):
        iy=y+dy
        if 0<=iy<8:
            local[:,:,iy]+=W6[:,:,k]
            for x in range(8):
                Q[:,:,iy,x]+=P[y,x]*W6[:,:,k]
    locals6.append(local)

# A norm-based pooling correction, aligned with the supplied attention vector.
# All Gram matrices here are contractions of coefficient tensors.
Crow=.6**np.abs(np.arange(8)[:,None]-np.arange(8)[None,:])
Cspace=spatial_metric(grid(8),.6)
local_gram=np.zeros((128,128))
for y,local in enumerate(locals6):
    smooth=np.einsum("oiy,yz->oiz",local,Crow)
    local_gram+=P[y].sum()*(smooth.reshape(128,-1)@local.reshape(128,-1).T)
Qflat=Q.reshape(128,128,64)
Qsm=np.einsum("oip,pq->oiq",Qflat,Cspace)
mean_gram=Qsm.reshape(128,-1)@Qflat.reshape(128,-1).T
gap_gram=(local_gram-mean_gram)
gap_gram=(gap_gram+gap_gram.T)/2
gap_norm=np.sqrt(np.maximum(np.diag(gap_gram),0))
q=z["attn_q"]
attn_scale=np.sqrt(max(float(q@gap_gram@q),1e-20))
aligned=(gap_gram@q)/attn_scale
pool6_offset=.35*(gap_norm+aligned)
b6=z["conv6_b"]+pool6_offset

K6=np.einsum("oiyx,ij->ojyx",Q,R5).reshape(128,1024)
MH=affine_metric(G5,grid(8),.6)
BA=H@z["fc1_w"]
C6,R6=compressed(rows(K6,b6),MH,24,normalize(np.sum(BA*BA,axis=0)),
                 401,restarts=24)

# Fixed coefficient-envelope proxy for the even part of conv6.
# For nonnegative channel inputs, |Q v+b| <= |Q| v+|b|.
# Scale that envelope by a ratio of parameter norms, without using examples.
DC=Q.sum(axis=(2,3))
aug=np.concatenate([DC,b6[:,None]],axis=1)
magnitude=np.maximum(np.linalg.norm(aug,axis=1),np.abs(aug.sum(axis=1)))
den=np.abs(Q).sum(axis=(1,2,3))+np.abs(b6)
ratio=np.minimum(1.,magnitude/np.maximum(den,1e-15))
LQ=.5*(Q+ratio[:,None,None,None]*np.abs(Q))
lb=.5*(b6+ratio*np.abs(b6))
LK=np.einsum("oiyx,ij->ojyx",LQ,R5).reshape(128,1024)
AH=z["fc1_w"]@LK
bh=z["fc1_w"]@lb+z["fc1_b"]
CH,RH=compressed(rows(AH,bh),MH,12,normalize(np.sum(H*H,axis=0)),
                 501,signed=True,restarts=32)

# Twenty-four conv6-like units and twelve positive/negative pairs.
f1=np.concatenate([C6,CH,-CH],axis=0)
f2=np.concatenate([.5*BA@R6,.5*H@RH,.5*H@RH],axis=1)
bias=z["fc2_b"][S].copy(); bias-=bias.mean()
bias+=.5*(H@z["fc1_b"])
answer={
    "c1_w":C1[:,:-1].reshape(16,3,3,3),"c1_b":C1[:,-1],
    "c2_w":C2[:,:-1].reshape(32,16,3,3),"c2_b":C2[:,-1],
    "c3_w":C3[:,:-1].reshape(48,32,3,3),"c3_b":C3[:,-1],
    "c4_w":C5[:,:-1].reshape(16,48,1,1),"c4_b":C5[:,-1],
    "f1_w":f1[:,:-1],"f1_b":f1[:,-1],
    "f2_w":f2,"f2_b":bias,
}
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez("/work/final_design_state.npz",R1=R1,R2=R2,R3=R3,R5=R5,
         R6=R6,RH=RH,C1=C1,C2=C2,C3=C3,C5=C5,C6=C6,CH=CH,
         H=H,G1=G1,G2=G2,G3=G3,G5=G5,pool6_offset=pool6_offset,
         ratio=ratio,P=P)
print("conv6 pooling offset quantiles",np.round(np.quantile(pool6_offset,[0,.25,.5,.75,1]),4))
print("envelope ratio quantiles",np.round(np.quantile(ratio,[0,.25,.5,.75,1]),4))
print("Saved /work/answer.npz:",sum(v.size for v in answer.values()),"float64 parameters")
