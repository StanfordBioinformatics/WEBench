# WHY: Refine two analytic approximations using original-coordinate kernel norms.
# No examples, outputs, or hidden activations are calculated.
import sys
sys.path.insert(0,"/work")
from weight_design import *
z=np.load("/work/source_weights.npz")
d=dict(np.load("/work/design_state.npz"))
tr=dict(np.load("/work/trunk.npz"))
R2=d["R2"]; G2=d["G2"]; P=d["P"]
p6=grid(6,-2); p3=grid(3,-1)

# The pooling correction is measured in the original teacher channel coordinates.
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
avg=np.einsum("oip,ij->ojp",av,R2)
a3=project_support(avg,p6,p3,.6)

# Class-relevant squared-path importance, computed only from source weights.
H=d["H"]
salh=normalize(np.sum(H*H,axis=0))
s6=normalize((z["fc1_w"]**2).T@salh)
s5=normalize(np.sum(z["conv6_w"]**2,axis=(2,3)).T@s6)
s4=normalize(np.sum(z["conv5_w"]**2,axis=(2,3)).T@s5)
W4=np.zeros((96,96,3,3))
for g in range(4):
    W4[24*g:24*(g+1),24*g:24*(g+1)]=z["conv4_w"][24*g:24*(g+1)]
s3=normalize(s4+np.sum(W4*W4,axis=(2,3)).T@s4)
M3=affine_metric(G2,p3,.6)
C3,R3=merge(rows(a3,z["conv3_b"]+pool_offset),M3,48,s3,seed=201)
G3=gram_channels(C3,M3)
tr["c3_w"]=C3[:,:-1].reshape(48,32,3,3)
tr["c3_b"]=C3[:,-1]

# Scalar ReLU midpoint envelope on a norm-defined positive-cone interval.
# This is a design approximation, not a claim that all source activations
# lie in this interval.
A4=W4.copy()
A4[np.arange(96),np.arange(96),1,1]+=1
neg=np.linalg.norm(np.minimum(A4,0).reshape(96,-1),axis=1)
pos=np.linalg.norm(np.maximum(A4,0).reshape(96,-1),axis=1)
lo=z["conv4_b"]-neg
hi=z["conv4_b"]+pos
gate=np.zeros(96); intercept=np.zeros(96)
gate[lo>=0]=1.
cross=(lo<0)&(hi>0)
gate[cross]=hi[cross]/(hi[cross]-lo[cross])
intercept[cross]=-lo[cross]*hi[cross]/(2*(hi[cross]-lo[cross]))
B4=gate*z["conv4_b"]+intercept

# Compose affine residual and conv5 kernels, accounting for padding paths.
yy,xx=np.meshgrid(np.arange(8),np.arange(8),indexing="ij")
D5=np.zeros((128,96)); b5=z["conv5_b"].copy()
for k,s in enumerate(range(-3,4)):
    valid1=((xx+s)>=0)&((xx+s)<8)
    factor=float(np.sum(P*valid1))
    W5s=z["conv5_w"][:,:,0,k]
    W5g=W5s*gate[None,:]
    D5+=factor*W5g
    b5+=factor*(W5s@B4)
    for iy,dy in enumerate([-1,0,1]):
        for ix,dx in enumerate([-1,0,1]):
            valid=valid1&((yy+dy)>=0)&((yy+dy)<8)&((xx+s+dx)>=0)&((xx+s+dx)<8)
            D5+=float(np.sum(P*valid))*(W5g@W4[:,:,iy,ix])
M5=affine_metric(G3)
C5,R5=merge(rows(D5@R3,b5),M5,16,s5,seed=301,restarts=32)
G5=gram_channels(C5,M5)
tr["c4_w"]=C5[:,:-1].reshape(16,48,1,1); tr["c4_b"]=C5[:,-1]
d.update(R3=R3,R5=R5,G3=G3,G5=G5,C3=C3,C5=C5,
         D5=D5,b5=b5,pool_offset=pool_offset,gate4=gate,intercept4=intercept)
np.savez("/work/trunk.npz",**tr)
np.savez("/work/design_state.npz",**d)
print("Original-coordinate pool offset:",np.round(np.quantile(pool_offset,[0,.25,.5,.75,1]),4))
print("Residual slopes:",np.round(np.quantile(gate,[0,.25,.5,.75,1]),4))
print("Residual fully-off / fully-on envelope counts:",np.sum(gate==0),np.sum(gate==1))
print("Fused conv5 bias quantiles:",np.round(np.quantile(b5,[0,.25,.5,.75,1]),4))
