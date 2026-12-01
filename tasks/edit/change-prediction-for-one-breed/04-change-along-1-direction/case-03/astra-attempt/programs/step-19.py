# WHY: Construct one analytic rank-one row replacement from feature summary statistics.
# No loss, regression, behavioral search, or network evaluation is performed.
import numpy as np
w=np.load("/work/weights.npz")
data=np.load("/work/measured.npz")
breed=data["breed"]
aug=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"]
                    for i in range(4,16)])
G=np.concatenate([data["g"][None,:,:],aug.reshape(5,36,128)],axis=0)
means=np.stack([G[:,breed==b,:].mean(axis=(0,1)) for b in range(16)])
seconds=np.stack([(G[:,breed==b,:]**2).mean(axis=(0,1)) for b in range(16)])
t=means[11]
m=means[np.arange(16)!=11].mean(axis=0)
second=seconds.mean(axis=0)
# Fixed channel equilibration, with a common floor to avoid amplifying nearly unused channels.
scale=np.sqrt(second+0.25*second.mean())
tt=t/scale
mm=m/scale
r=tt-mm*(mm@tt)/(mm@mm)
# The shared-mean projection supplies a scale-adaptive half-prototype threshold.
v=(r/(r@tt)-0.5*mm/(mm@tt))/scale
j=100
B=w["fc2_w"]
margin=B[1,j]-np.max(B[[0,2,3],j])
assert margin>0
gain=128.0/margin
U=np.zeros((128,1),dtype=np.float64)
U[j,0]=1.0
V=np.empty((1,129),dtype=np.float64)
V[0,:128]=gain*v-w["fc1_w"][j]
V[0,128]=-w["fc1_b"][j]
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_statistics.npz",means=means,seconds=seconds,
         scale=scale,target=t,background=m,residual=r,direction=v)
print("Replacement unit:",j)
print("Its four output weights:",B[:,j])
print("Destination advantage:",margin,"fixed gain:",gain)
print("Original unit's measured maximum activation:",data["h"][:,j].max())
print("Scaled target/background norms:",np.linalg.norm(tt),np.linalg.norm(mm))
print("Residual norm:",np.linalg.norm(r))
print("U,V shapes:",U.shape,V.shape,"maximum entry:",max(abs(U).max(),abs(V).max()))
