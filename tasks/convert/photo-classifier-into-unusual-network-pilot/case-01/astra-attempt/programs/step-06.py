# WHY: Construct one candidate entirely from supplied weights, analytic activation transformations,
# kernel decomposition, and the previously verified spatial mean-recovery identity.
import numpy as np
from scipy.linalg import null_space
from pathlib import Path
S=np.load("/work/source_weights.npz")
P=np.load("/work/pool1_kernel.npy")
R=np.load("/work/mean_recovery.npz")
A=S["w1"]; B=S["w2"]; d=S["head"][:,1]-S["head"][:,0]
db=float(S["bias"][1]-S["bias"][0])

# Rank-8 separable approximation, constrained to preserve per-color horizontal DC and first moments.
M=P.transpose(0,2,1,3).reshape(32,12)
importance=np.sqrt(np.sum((B*d[:,None,None,None])**2,axis=(0,2,3)))
importance/=np.sqrt(np.mean(importance**2))
row_scale=np.repeat(importance,4)
Mw=M*row_scale[:,None]
_,ss,vh=np.linalg.svd(Mw,full_matrices=False)
row_basis=vh[:9]
C=np.zeros((12,6))
for c in range(3):
    C[4*c:4*c+4,2*c]=1
    C[4*c:4*c+4,2*c+1]=np.arange(4)-1.5
N=null_space(C.T@row_basis.T)
G=Mw@row_basis.T@N
ev,Q=np.linalg.eigh(G.T@G)
q=row_basis.T@N@Q[:,0]
q/=np.linalg.norm(q)
Mh=M-np.outer(M@q,q)
u,s,v=np.linalg.svd(Mh*row_scale[:,None],full_matrices=False)
H=v[:8]*np.sqrt(s[:8,None])
V=(u[:,:8]*np.sqrt(s[:8]))/row_scale[:,None]
Mhat=V@H
Khat=Mhat.reshape(8,4,3,4).transpose(0,2,1,3)
print("weighted rank8 relative kernel error",np.linalg.norm((Mhat-M)*row_scale[:,None])/np.linalg.norm(Mw))
print("unweighted relative kernel error",np.linalg.norm(Mhat-M)/np.linalg.norm(M))
print("DC / first-moment error",np.max(np.abs((Mhat-M)@C)))
print("discarded-mode eigenvalue",ev[0])

shapes={
"w1":(8,3,1,7),"b1":(8,),
"w2":(8,8,7,1),"b2":(8,),
"w3":(8,1,3,3),"b3":(8,),
"w4":(12,8,1,1),"b4":(12,),
"w5a":(12,12,3,3),"b5a":(12,),
"w5b":(12,12,3,3),"b5b":(12,),
"w6":(12,12,3,3),"b6":(12,),
"w8":(16,12,2,2),"b8":(16,),
"w9":(16,16,3,3),"b9":(16,),
"w10":(16,2),"b10":(2,)}
T={k:np.zeros(shape,dtype=np.float64) for k,shape in shapes.items()}

# Fixed rectifier mechanism: snake's horizontal tangent is at -pi/4.
c0=np.pi/4-0.5
L1=np.sqrt(np.sum(A*A,axis=(1,2,3))+
           np.sum(A,axis=(1,2,3))**2+S["b1"]**2)
a1=np.pi/(2*L1)
horizontal_scale=0.25/np.sum(np.abs(H),axis=1)
T["b1"][:]=1.0
for m in range(8):
    # The +1-pixel phase shift centers the next stride-2 stage on source pooling cells.
    T["w1"][m,:,0,3:7]=H[m].reshape(3,4)*horizontal_scale[m]
V=V.reshape(8,4,8).transpose(0,2,1)
for i in range(8):
    for m in range(8):
        T["w2"][i,m,3:7,0]=-a1[i]*V[i,m]/horizontal_scale[m]
T["b2"][:]=a1*S["b1"]
for i in range(8):
    T["w3"][i,0,1,1]=1/(2*a1[i])
T["b3"][:]=c0/(2*a1)

# Conservative bounds over [-1,1] establish the near-linear transport scales.
Z1=np.sum(abs(Khat),axis=(1,2,3))+abs(S["b1"])
U1=Z1/2+(1+c0)/(2*a1)
sin_scale=1e-4/max(U1)
for i in range(8):
    T["w4"][i,7-i,0,0]=sin_scale
Z2=np.einsum("oiyx,i->o",abs(B),U1)+abs(S["b2"])
transport_scale=0.25/Z2
for o in range(12):
    T["w5a"][o,:8]=B[o]*(transport_scale[o]/sin_scale)
T["b5a"][:]=S["b2"]*transport_scale
T["b5b"][:]=1.0
# tri(1+tri(1+z)) = z whenever |z| <= 1.
for i in range(12):
    T["w6"][i,i,1,1]=1.0
T["b6"][:]=1.0

# Second rectifier proxy: [snake(a*z-pi/12)+c0]/(1.5*a).
# Its horizontal tangent is at z=-pi/(6*a), and it matches z at z=pi/(3*a).
L2=np.sqrt(np.einsum("oiyx,i->o",B*B,(L1/2)**2)+S["b2"]**2)
a2=np.pi/(3*L2)
beta=-np.pi/12
kappa=1.5
for i in range(12):
    T["w8"][i,i,:,:]=a2[i]/(4*transport_scale[i])
T["b8"][:12]=beta
# A constant carrier creates the four corner masks.
T["b8"][12]=np.pi

# Main and auxiliary output maps are kept in softsign's linear regime.
vbound=Z2/kappa+(abs(beta)+1)/(kappa*a2)
gbound=np.dot(abs(d),vbound)
Knorm=np.sum(abs(R["kernels"][0]))
auxbound=Knorm*gbound
anchor_amplitude=2*auxbound+1
eps=1e-12/(1+anchor_amplitude+auxbound+max(vbound))
for i in range(12):
    T["w9"][i,i,1,1]=eps/(kappa*a2[i])
for j in range(4):
    for i in range(12):
        T["w9"][12+j,i]=eps*R["kernels"][j]*d[i]/(kappa*a2[i])
    T["w9"][12+j,12]=eps*anchor_amplitude*R["masks"][j]/np.pi
T["w10"][:12,0]=-d/(2*eps)
T["w10"][:12,1]= d/(2*eps)
T["w10"][12:,0]=-1/(2*eps)
T["w10"][12:,1]= 1/(2*eps)
score_bias=db+np.dot(d,c0/(kappa*a2))-15*anchor_amplitude/4
T["b10"][:]=[-score_bias/2,score_bias/2]

np.savez("/work/answer.npz",**T)
np.savez("/work/conversion_analysis.npz",
         L1=L1,a1=a1,L2=L2,a2=a2,Z1=Z1,U1=U1,Z2=Z2,
         eps=eps,anchor_amplitude=anchor_amplitude,gbound=gbound,
         sin_scale=sin_scale,transport_scale=transport_scale,
         Mhat=Mhat,horizontal_scale=horizontal_scale,d=d,
         score_bias=score_bias)
print("L1",L1)
print("L2",L2)
print("first-feature absolute bounds",U1)
print("second-preactivation absolute bounds",Z2)
print("sine argument bound",sin_scale*max(U1))
print("tri transport argument bound",max(transport_scale*Z2))
print("auxiliary anchor amplitude",anchor_amplitude,"softsign scale",eps)
print("parameters",sum(t.size for t in T.values()),"all finite",all(np.isfinite(t).all() for t in T.values()))
print("saved",Path("/work/answer.npz").stat().st_size,"bytes")
