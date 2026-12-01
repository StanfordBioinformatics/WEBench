# WHY: build_answer — encode the weight-only repair and bound arithmetic over the entire allowed input domain.
import numpy as np

d=np.load("/work/original_head.npz")
A,B=d["A"],d["B"]
r=np.load("/work/repair_design.npz")
m=np.load("/work/fc1_common_modes.npz")
C=r["C"]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
strength=float(m["shrink"])*float(m["S"][0])
U1[:,0]=-np.sqrt(strength)*m["U"][:,0]
V1[:,0]=np.sqrt(strength)*m["Vt"][0]
U2=np.eye(12,dtype=np.float64)
V2=np.asarray((C-B).T,dtype=np.float64)

np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
Ap=A+U1@V1.T
Bp=B+U2@V2.T
print("build_answer")
print("edit ranks",np.linalg.matrix_rank(U1@V1.T),np.linalg.matrix_rank(U2@V2.T))
print("edit norms",np.linalg.norm(Ap-A),np.linalg.norm(Bp-B))
print("preserved linear weight-product error",np.linalg.norm(Bp[:,:128]@(Ap-A)))
print("submitted numbers",sum(x.size for x in [U1,V1,U2,V2]))
print("finite tensors",all(np.isfinite(x).all() for x in [U1,V1,U2,V2]))

# Channelwise absolute bounds valid for every input with |x| <= 100.
# These are interval bounds, not activations computed for any chosen input.
def conv_bound(k, incoming, groups=1):
    w=np.abs(np.asarray(W[f"conv{k}_w"]))
    b=np.abs(np.asarray(W[f"conv{k}_b"]))
    out=np.empty(w.shape[0])
    per_in=len(incoming)//groups
    per_out=len(out)//groups
    for group in range(groups):
        sl=slice(group*per_out,(group+1)*per_out)
        ins=incoming[group*per_in:(group+1)*per_in]
        out[sl]=w[sl].sum(axis=(2,3))@ins+b[sl]
    return out*1.0001

bound=np.full(3,100.)
for k in [1,2,3]:
    bound=conv_bound(k,bound)
    print("domain bound through conv",k,float(bound.max()))
bound=(bound+conv_bound(4,bound,groups=4))*1.0001
for k in [5,6]:
    bound=conv_bound(k,bound)
    print("domain bound through conv",k,float(bound.max()))
attention_score_bound=np.abs(W["attn_q"])@bound
# Attention pooling is a convex combination of spatial features.
hidden_bound=(np.abs(Ap[:,:128])@bound+np.abs(Ap[:,-1]))*1.0001
logit_bound=(np.abs(Bp[:,:128])@hidden_bound+np.abs(Bp[:,-1]))*1.0001
print("attention-score absolute bound",float(attention_score_bound))
print("candidate logit absolute bound",float(logit_bound.max()))
assert logit_bound.max()<1e30

z=np.load("/work/answer.npz")
assert set(z.files)=={"U1","V1","U2","V2"}
for key,shape in {"U1":(128,12),"V1":(129,12),"U2":(12,12),"V2":(129,12)}.items():
    assert z[key].shape==shape and z[key].dtype==np.float64
print("saved /work/answer.npz")
