# WHY: Construct the stated analytic, weight-only merge and bound numerical source-unit suppression over the input domain.
import numpy as np
A=np.load("/work/weight_copy.npz")
V=A["fc2_w"].astype(np.float64)
b=A["fc2_b"].astype(np.float64)
pairs=A["redirect"].astype(int)
mean_w=V.mean(axis=0)
mean_b=b.mean()
Q=V-mean_w
qb=b-mean_b

new_w=V.copy()
new_b=b.copy()
records=[]
for s,t in pairs:
    rows=Q[[s,t]]
    gram=rows@rows.T
    coeff=np.linalg.solve(gram,np.diag(gram))
    merged=coeff@rows
    new_w[t]=mean_w+merged
    new_b[t]=mean_b+coeff@qb[[s,t]]+np.log(2.0)
    residual=np.max(np.abs(rows@merged-np.diag(gram)))
    records.append((int(s),int(t),coeff.tolist(),float(np.linalg.norm(merged)),
                    float(new_b[t]),float(residual)))

suppression=100000.0
for s,t in pairs:
    new_w[s]=new_w[t]
    new_b[s]=new_b[t]-suppression

# Conservative magnitude bounds, not evaluation at any particular input.
# A factor of two per affine stage leaves substantial float32-roundoff slack.
def conv_bound(name, u, groups=1):
    w=A[name+"_w"]
    bias=A[name+"_b"]
    cin_group=w.shape[1]
    cout_group=w.shape[0]//groups
    out=np.empty(w.shape[0],dtype=np.float64)
    for group in range(groups):
        sl=slice(group*cout_group,(group+1)*cout_group)
        uc=u[group*cin_group:(group+1)*cin_group]
        out[sl]=np.sum(np.abs(w[sl])*uc[None,:,None,None],axis=(1,2,3))+np.abs(bias[sl])
    return 2.0*out

u=np.full(3,100.0)
u=conv_bound("conv1",u)
u=conv_bound("conv2",u)
u=conv_bound("conv3",u)  # ReLU and max pooling cannot increase the bound.
u=2.0*(u+conv_bound("conv4",u,groups=4))
u=conv_bound("conv5",u)
u=conv_bound("conv6",u)
# Attention pooling is a convex combination of spatial features.
u=2.0*(np.abs(A["fc1_w"])@u+np.abs(A["fc1_b"]))
logit_bound=np.max(np.abs(new_w)@u+np.abs(new_b))
roundoff_scale=256*np.finfo(np.float64).eps*logit_bound
assert roundoff_scale < suppression/4

assert new_w.shape==(20,128) and new_b.shape==(20,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w))<=1e6 and np.max(np.abs(new_b))<=1e6
np.savez("/work/answer.npz",
         new_fc2_w=new_w.astype(np.float64),
         new_fc2_b=new_b.astype(np.float64))

print("source, target, coefficients, merged contrast norm, bias, alignment residual")
for record in records:
    print(record)
unchanged=sorted(set(range(20))-set(pairs.ravel().tolist()))
print("Unmerged rows exactly unchanged:",np.array_equal(new_w[unchanged],V[unchanged])
      and np.array_equal(new_b[unchanged],b[unchanged]))
print("Conservative logit magnitude bound:",logit_bound)
print("Conservative float64 roundoff scale:",roundoff_scale)
print("Suppression margin:",suppression)
print("Saved /work/answer.npz")
