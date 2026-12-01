# WHY: Construct the predeclared analytic relay using means, second moments, and weight-only bounds.
import numpy as np, json
D=np.load("/work/measured.npz")
G0=D["G"]
Ga=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__features"]
                   for i in range(4,25)])
meta=np.load("/work/aug_metadata.npy")
orbit=np.empty((10,36,128),dtype=np.float64)
orbit[0]=G0
for row,(t,i) in zip(Ga,meta):
    orbit[t,i]=row
np.save("/work/feature_orbit.npy",orbit)

target=orbit[:,:4].reshape(-1,128)
retention=orbit[:,4:].reshape(-1,128)
m=target.mean(axis=0)
C=retention.T@retention/len(retention)
ridge=np.trace(C)/128
q=np.linalg.solve(C+ridge*np.eye(128),m)
v=q/(m@q)

w=np.load("/work/weights.npz")
A=w["fc1_w"]; b=w["fc1_b"]; B=w["fc2_w"]; c=w["fc2_b"]
Ab=np.column_stack([A,b])
margins=B[1]-np.max(B[[0,2,3]],axis=0)
deletion_bound=np.ptp(B,axis=0)*np.linalg.norm(np.maximum(Ab,0),axis=1)
eligible=np.flatnonzero(margins>0)
j=int(eligible[np.argmax(margins[eligible]/deletion_bound[eligible])])

# Since g is nonnegative, relu(A g+b) <= A_+ g+b_+ componentwise.
# This is a linear upper bound built from weights, not a head evaluation.
source_difference=B[2]-B[1]
S=(np.maximum(source_difference,0) @
   (np.maximum(A,0)@m+np.maximum(b,0))
   +max(float(c[2]-c[1]),0.0))
gain=2*S/margins[j]
new_row=np.r_[gain*v,-gain*0.5]
U=np.zeros((128,1),dtype=np.float64)
U[j,0]=1.
V=(new_row-Ab[j])[None,:].astype(np.float64)
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/relay_summary.npz",m=m,C=C,v=v,ridge=ridge,
         j=j,S=S,gain=gain)
print("Relay neuron:",j)
print("Relay output weights:",B[:,j])
print("Ridge:",ridge,"source-gap bound:",S,"gain:",gain)
print("U shape/range:",U.shape,U.min(),U.max())
print("V shape/range:",V.shape,V.min(),V.max())
print("Aggregate template statistics (not individual head activations):")
for name,data in [("target",target),
                  ("close",orbit[:,4:12].reshape(-1,128)),
                  ("unrelated",orbit[:,12:].reshape(-1,128))]:
    mean=data.mean(0)
    centered=data-mean
    cov=centered.T@centered/len(data)
    print(name,"mean",float(v@mean),"std",float(np.sqrt(max(0.,v@cov@v))))
