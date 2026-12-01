# WHY: Write three prespecified analytic concept-injection edits from summary directions and fixed weights.
import numpy as np, json
S=np.load("/work/summaries.npz")
K=np.load("/work/carrier.npz")
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
means=S["means"]; angular=S["angular"]
mt=means[3]
mn=0.5*means[:3].mean(0)+0.5*means[4:].mean(0)
active=K["coeff"]>1e-8
J=K["J"][active]; coeff=K["coeff"][active]
strength=16.0
designs={}

# Plane perpendicular to the measured mean contrast, offset 1/4 of a
# half-separation toward the target summary (5/8 along negative -> target).
d=mt-mn
offset=-d@(0.5*(mt+mn))-0.125*(d@d)
den=d@mt+offset
designs["euclidean"]=(d/den,offset/den)

def angular_plane(t,n,P):
    t=t/np.linalg.norm(t); n=n/np.linalg.norm(n)
    cosine=float(t@n)
    # Fixed quarter-half-separation guard; no empirical threshold search.
    guard=0.25*(1-cosine)/(1+cosine)
    d=P@((t-n)-guard*(t+n))
    return d/(d@mt),0.0

ta=angular[3]
na=0.5*angular[:3].mean(0)+0.5*angular[4:].mean(0)
designs["angular"]=angular_plane(ta,na,np.eye(128))

# Weight-only spectral attenuation of directions strongly used by the old head.
ev,Q=np.linalg.eigh(A.T@A)
P=(Q*(1+ev)**(-0.5))@Q.T
designs["residual"]=angular_plane(P@mt,P@mn,P)

manifest={}
for name,(v,bias) in designs.items():
    U=np.zeros((128,8),dtype=np.float64)
    V=np.zeros((8,129),dtype=np.float64)
    for k,(j,a) in enumerate(zip(J,coeff)):
        U[j,k]=1.0
        V[k,:128]=strength*a*v-A[j]
        V[k,128]=strength*a*bias-b[j]
    path=f"/work/{name}.npz"
    np.savez(path,U=U,V=V)
    manifest[name]={"file":path,"rows":J.tolist(),"strength":strength,
                    "direction_norm":float(np.linalg.norm(v)),
                    "bias":float(bias),"rank_bound":len(J)}
    print(name,manifest[name])
np.savez("/work/design_directions.npz",
         **{name:np.r_[v,bias] for name,(v,bias) in designs.items()})
with open("/work/designs.json","w") as f:
    json.dump(manifest,f,indent=2)
