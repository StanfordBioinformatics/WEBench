# WHY: Write a fixed portfolio of rank-at-most-four edits using only the inspected weights and stated mechanisms.
import numpy as np, json
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; b=z["b2"]; C=z["W3"]
f=np.load("/work/design_features.npz"); m=f["groups"]; s=f["sneaker"]
aug=np.c_[B,b]; closed=m[2]+s; contrast=closed-m[1]
R=np.array([26,114,111,55])
d=C[7,R]-C[5,R]
gain=np.maximum(C[5],0).sum()
r=gain*d/(d@d)
def save(name, U, V):
    U=np.asarray(U,dtype=np.float64); V=np.asarray(V,dtype=np.float64)
    assert U.shape==(128,4) and V.shape==(129,4)
    np.savez("/work/"+name+".npz",U=U,V=V)
    print(name,"delta norm",np.linalg.norm(U@V.T),"rank",np.linalg.matrix_rank(U@V.T))
def additive(name,vec):
    U=np.zeros((128,4)); V=np.zeros((129,4))
    U[R,0]=r; V[:,0]=vec
    save(name,U,V)
additive("closed_add",closed)
additive("contrast_add",contrast)
U=np.zeros((128,4)); V=np.zeros((129,4))
for j,i in enumerate(R):
    U[i,j]=1; V[:,j]=r[j]*contrast-aug[i]
save("contrast_replace",U,V)
# Spatial detector scaling is fixed by alignment between weight tensors.
P=np.load("/work/spatial_weight_targets.npy")
sp={}
for method in ["ridge","balanced"]:
    D=np.load("/work/spatial_"+method+".npy")
    # D contains the factor-two linear-part correction for a rectified first layer.
    alignment=np.einsum("ij,ij->i",.5*D@A,P)/np.einsum("ij,ij->i",P,P)
    D=D/alignment[:,None]
    sp[method]=D
    print(method,"weight alignment",alignment,"decoder top coefficients")
    q=D.mean(0)
    print([(int(i),round(q[i],4)) for i in np.argsort(q)[-10:][::-1]])
    print([(int(i),round(q[i],4)) for i in np.argsort(q)[:10]])
    # Two broad shaft detectors use only the two smallest outgoing-weight columns.
    vecs=[D[[0,2]].mean(0),D[[1,3]].mean(0)]
    U=np.zeros((128,4)); V=np.zeros((129,4))
    for j,i in enumerate([26,114]):
        v=np.r_[vecs[j],-.30-vecs[j]@z["b1"]]
        scale=24.0/(C[7,i]-C[5,i])
        U[i,j]=1; V[:,j]=scale*v-aug[i]
    save("shaft_"+method,U,V)
# Hybrid: two balanced spatial detectors plus two closed-footwear additions.
U=np.zeros((128,4)); V=np.zeros((129,4))
D=sp["balanced"]
for j,i in enumerate([26,114]):
    vec=D[[0,2] if j==0 else [1,3]].mean(0)
    v=np.r_[vec,-.30-vec@z["b1"]]
    U[i,j]=1; V[:,j]=12.0/(C[7,i]-C[5,i])*v-aug[i]
for j,i in enumerate([111,55],2):
    U[i,j]=1; V[:,j]=(gain/2)/(C[7,i]-C[5,i])*closed
save("hybrid",U,V)
names=["closed_add","contrast_add","contrast_replace","shaft_ridge","shaft_balanced","hybrid"]
json.dump({"candidates":names,"gain":float(gain),
           "design":"Frozen weight-only edits; no network executions used."},
          open("/work/candidate_manifest.json","w"))
# A valid fallback file is present before measurements.
import shutil
shutil.copyfile("/work/shaft_balanced.npz","/work/answer.npz")
