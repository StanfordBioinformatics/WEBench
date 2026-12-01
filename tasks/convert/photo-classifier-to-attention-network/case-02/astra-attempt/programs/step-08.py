# WHY: Compile the stated weight-only conversion; no network is evaluated here.
import numpy as np
from pathlib import Path

S=np.load("/work/source_weights.npz")
D=np.load("/work/algebra.npz")
C=np.load("/work/condensed.npz")
K,T,H=C["K"],C["T"],C["H"]
M=4096.0
ref,ap,am=61,62,63
A=np.arange(32)
B=np.arange(32,48)
Y=np.arange(48,55)
Z=np.arange(55,61)
amp=31.0

N={"E":np.zeros((64,192)), "P":np.zeros((64,64))}
for l in range(2):
    pre=f"b{l}_"
    shapes={"g1":(64,),"be1":(64,),"Wq":(64,64),"Wk":(64,64),
            "Wv":(64,64),"Wo":(64,64),"bo":(64,),
            "g2":(64,),"be2":(64,),"W1":(128,64),"b1":(128,),
            "W2":(64,128),"b2":(64,)}
    for k,sh in shapes.items(): N[pre+k]=np.zeros(sh)
    N[pre+"g1"][:]=M/np.sqrt(32)
    N[pre+"g2"][:]=M/np.sqrt(32)
N["O"]=np.zeros((8,64)); N["ob"]=np.zeros(8)

# Every six-bit vector occurs once. Gray ordering also follows the patch grid.
codes=np.empty((64,6))
for p in range(64):
    r,c=divmod(p,8)
    gr,gc=r^(r>>1),c^(c>>1)
    codes[p]=[2*((gr>>j)&1)-1 for j in range(3)]+[
              2*((gc>>j)&1)-1 for j in range(3)]
N["P"][:,Z]=codes
N["P"][:,ap]=M; N["P"][:,am]=-M

# Helpers express coordinates and constants after centering by LayerNorm.
def coord(row,idx,value=1.0):
    row[idx]+=value
    row[ref]-=value
def const(row,value):
    row[ap]+=value/(2*M)
    row[am]-=value/(2*M)

# Importance is computed from composed weight columns, not responses.
importance=D["mu1"]*np.linalg.norm(K,axis=0)
chosen=np.argsort(-importance)[:24]
linear=np.setdiff1d(A,chosen)
F=S["conv1_w"]
Ac=F.sum((2,3))
rgb_center=np.linalg.lstsq(Ac,-(S["conv1_b"]-S["conv1_b"].mean()),rcond=None)[0]
beta1=S["conv1_b"]+Ac@rgb_center

# Patch-local copies of the source's first filters.
for i in range(32):
    patch=np.zeros((3,8,8))
    patch[:,3:6,2:7]=F[i]  # source conv1 center (4,4)
    if i in chosen:
        N["E"][i]=patch.reshape(-1)
        N["P"][:,i]=S["conv1_b"][i]
    else:
        N["E"][i]=.5*patch.reshape(-1)
        N["P"][:,i]=D["mu1"][i]+.5*(S["conv1_b"][i]-beta1[i])

# r(z) = z + 1.5*s*tanh(-.75*z/s-1.125) + 1.4*s.
# Independent binary keys make each selected coordinate a separate tanh.
scales=np.sqrt(2*np.pi)*D["mu1"]
for h in range(4):
    for j in range(6):
        i=int(chosen[6*h+j]); row=16*h+j
        coord(N["b0_Wq"][row],i,-3.0/scales[i])
        const(N["b0_Wq"][row],-4.5)
        coord(N["b0_Wk"][row],int(Z[j]))
        coord(N["b0_Wv"][row],int(Z[j]))
        N["b0_Wo"][i,row]=1.5*scales[i]
        N["b0_bo"][i]=1.4*scales[i]

# Centered affine condensation of conv2, conv3/pool, and residual conv4.
# Retain all 128 conv5 ReLUs in the first MLP.
N["b0_W1"][:,A]=K
N["b0_W1"][:,ref]=-K.sum(1)
N["b0_b1"][:]=D["beta5"]-K@D["mu1"]
N["b0_W2"][B,:]=H
N["b0_b2"][B]=-H@D["mu5"]

# Pooling key inherited from the source; projected through the bottleneck.
poolkey=.5*S["attn_q"]@D["A6"]@H.T

# A modest position prior from valid kernel-weight energy at image boundaries.
coverage=[]
for layer in [5,6]:
    w=S[f"conv{layer}_w"]
    energy=np.sum(w*w,axis=(0,1)).reshape(-1)
    cv=np.array([sum(energy[j] for j in range(7) if 0<=p+j-3<8)
                 for p in range(8)])
    coverage.append(cv/cv.max())
prior=np.array([.5*(np.log(coverage[1][p//8])+np.log(coverage[0][p%8]))
                for p in range(64)])
priorcoef=np.linalg.lstsq(codes,prior-prior.mean(),rcond=None)[0]

for h in range(4):
    row=16*h
    const(N["b1_Wq"][row],4.0)
    for j in range(16):
        coord(N["b1_Wk"][row],int(B[j]),poolkey[j])
        coord(N["b1_Wv"][row+j],int(B[j]))
        N["b1_Wo"][B[j],row+j]=amp/4
    for j in range(6):
        coord(N["b1_Wk"][row],int(Z[j]),priorcoef[j])

# Keep the full source fc1/fc2 head, modulo a class-common logit offset.
mu6=np.full(128,float(D["mu5"].mean()))+.5*D["beta6"]
head=T@H.T/(amp+1)
N["b1_W1"][:,B]=head
N["b1_W1"][:,ref]=-head.sum(1)
N["b1_b1"][:]=S["fc1_b"]+S["fc1_w"]@mu6
N["b1_W2"][Y,:]=S["fc2_w"][:7]-S["fc2_w"][7]
N["ob"][:7]=S["fc2_b"][:7]-S["fc2_b"][7]
N["O"][np.arange(7),Y]=1.0

N={k:np.asarray(v,dtype=np.float64) for k,v in N.items()}
assert sum(v.size for v in N.values())==83464
assert all(np.isfinite(v).all() for v in N.values())
np.savez("/work/answer.npz",**N)
Path("/work/design.txt").write_text(
    "Fixed weight-only approximation: 24 positional-attention rectifier surrogates; "
    "8 affine first-channel surrogates; centered conv2/3/4 condensation; "
    "128 conv5 ReLUs; 16-dimensional weight-SVD bottleneck; "
    "source-derived attention pooling; affine conv6; full fc1/fc2 head. "
    "No fitting to examples, outputs, activations, or EXECUTE results.\n")
print("Saved /work/answer.npz")
print("Parameters:",sum(v.size for v in N.values()),"arrays:",len(N))
print("Nonlinear first-layer channels:",chosen.tolist())
print("Largest absolute parameter:",max(float(abs(v).max()) for v in N.values()))
print("Pooling-key norm:",float(np.linalg.norm(poolkey)))
