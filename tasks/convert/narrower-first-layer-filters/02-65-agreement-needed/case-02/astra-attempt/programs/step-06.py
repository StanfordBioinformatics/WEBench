# WHY: Construct the 3x3 layer entirely from weight-space projections.
# Backward squared-weight path sums are geometry/weight calculations, not
# network outputs or hidden activations for any input.
import numpy as np

z=np.load("/work/source_weights.npz")
m=np.load("/work/metric_analysis.npz")
p=np.load("/work/color_metric.npz")["regularized"]
U=m["U"]; pos=m["pos"]; d2=m["d2"]
w=z["conv1_w"]; wc=np.einsum("ac,ocuv->oauv",U,w).reshape(32,45)
keep_sp=np.where(np.abs(pos[:,1])<=1)[0]
keep=np.concatenate([15*c+keep_sp for c in range(3)])

def backward_squared_paths(r,w,insize,stride=1,pad=(0,0),dilation=1,groups=1):
    co,ci_g,kh,kw=w.shape
    ci=ci_g*groups
    hi,wi=insize
    ho,wo=r.shape[1:]
    ans=np.zeros((ci,hi,wi),dtype=np.float64)
    co_g=co//groups
    for ky in range(kh):
        ys=stride*np.arange(ho)+dilation*ky-pad[0]
        oy=np.where((ys>=0)&(ys<hi))[0]
        iy=ys[oy]
        for kx in range(kw):
            xs=stride*np.arange(wo)+dilation*kx-pad[1]
            ox=np.where((xs>=0)&(xs<wi))[0]
            ix=xs[ox]
            if not len(oy) or not len(ox):
                continue
            for g in range(groups):
                coidx=np.arange(g*co_g,(g+1)*co_g)
                ciidx=np.arange(g*ci_g,(g+1)*ci_g)
                rr=r[np.ix_(coidx,oy,ox)].reshape(co_g,-1)
                ww=w[coidx,:,ky,kx]**2
                value=(ww.T@rr).reshape(ci_g,len(oy),len(ox))
                ans[np.ix_(ciidx,iy,ix)]+=value
    return ans/ans.sum()

fc2=z["fc2_w"]-z["fc2_w"].mean(axis=0,keepdims=True)
head=(z["fc1_w"]**2).T @ np.sum(fc2**2,axis=0)
r=np.broadcast_to(head[:,None,None],(128,8,8)).copy()
r/=r.sum()
r=backward_squared_paths(r,z["conv6_w"],(8,8),pad=(3,0))
r=backward_squared_paths(r,z["conv5_w"],(8,8),pad=(0,3))
residual=z["conv4_w"].copy()
for o in range(96):
    residual[o,o%24,1,1]+=1.
r=backward_squared_paths(r,residual,(8,8),pad=(1,1),groups=4)
# Equal geometric routing through each 2x2 pooling cell.
r=np.repeat(np.repeat(r,2,axis=1),2,axis=2)/4
r=backward_squared_paths(r,z["conv3_w"],(16,16),pad=(2,2),dilation=2)
r=backward_squared_paths(r,z["conv2_w"],(32,32),stride=2,pad=(2,1))
spatial=r.sum(axis=0)
spatial/=spatial.sum()
valid=np.array([[(0<=2*i+y<64) and (0<=2*j+x<64)
                 for y,x in pos] for i in range(32) for j in range(32)],float)
mask=valid.T @ (spatial.reshape(-1,1)*valid)
print("Path-weighted boundary fractions [top,bottom,left,right]:",
      spatial[0].sum(),spatial[-1].sum(),spatial[:,0].sum(),spatial[:,-1].sum())

vl,vr,vb,bl,bc,tl,tc=np.exp(p[:7])
rho,ar,ab,kappa=p[7:]
a=np.array([1.,ar,ab])
Bl=vl*np.outer(a,a)
Bc=np.zeros((3,3))
Bc[1,1]=vr;Bc[2,2]=vb
Bc[1,2]=Bc[2,1]=rho*np.sqrt(vr*vb)
Kl=(1+d2/tl**2)**(-bl)
Kc=(1+d2/tc**2)**(-bc)
quantization_floor=(4/255)**2/12
C0=np.kron(Bl,Kl)+np.kron(Bc,Kc)+quantization_floor*np.eye(45)
C=C0*np.tile(mask,(3,3))
K=C[np.ix_(keep,keep)]
cross=C[:,keep]
# B encodes one DC constraint for each orthonormal color coordinate.
B=np.kron(np.eye(3),np.ones((9,1)))
KiB=np.linalg.solve(K,B)
constraint_inverse=np.linalg.inv(B.T@KiB)
dc=wc.reshape(32,3,15).sum(axis=2)
unconstrained=np.linalg.solve(K,(wc@cross).T).T
projected=unconstrained+(dc-unconstrained@B)@constraint_inverse@KiB.T
minimum_dc=dc@constraint_inverse@KiB.T
detail=projected-minimum_dc

n_source=np.einsum("oi,ij,oj->o",wc,C,wc)
n_projected=np.einsum("oi,ij,oj->o",projected,K,projected)
n_dc=np.einsum("oi,ij,oj->o",minimum_dc,K,minimum_dc)
n_detail=np.einsum("oi,ij,oj->o",detail,K,detail)
gain=np.ones(32)
lost=(n_source>n_projected)&(n_detail>1e-14)
gain[lost]=np.sqrt(np.maximum(n_source[lost]-n_dc[lost],0)/n_detail[lost])
final_modes=minimum_dc+gain[:,None]*detail
final_w=np.einsum("ac,oauv->ocuv",U,final_modes.reshape(32,3,3,3))
final_b=np.asarray(z["conv1_b"],dtype=np.float64).copy()
final_w=np.asarray(final_w,dtype=np.float64)

embedded=np.zeros_like(wc);embedded[:,keep]=final_modes
error=wc-embedded
err2=np.einsum("oi,ij,oj->o",error,C,error)
n_final=np.einsum("oi,ij,oj->o",final_modes,K,final_modes)
print("Detail gains:",np.round(gain,4))
print("Retained norm before restoration:",np.round(np.sqrt(n_projected/n_source),4))
print("Final/source metric norm:",np.round(np.sqrt(n_final/n_source),4))
print("Relative coefficient error:",np.round(np.sqrt(err2/n_source),4))
print("Mean relative squared coefficient error:",float(np.mean(err2/n_source)))
print("Maximum DC discrepancy:",np.max(np.abs(final_w.sum(axis=(2,3))-w.sum(axis=(2,3)))))
print("Coefficient range:",final_w.min(),final_w.max())
print("Target-metric condition number:",np.linalg.cond(K))
print("Bias exactly unchanged:",np.array_equal(final_b,z["conv1_b"]))
assert final_w.shape==(32,3,3,3)
assert final_b.shape==(32,)
assert np.isfinite(final_w).all() and np.isfinite(final_b).all()
assert max(np.max(np.abs(final_w)),np.max(np.abs(final_b)))<=1e6
np.savez("/work/answer.npz",conv1_w=final_w,conv1_b=final_b)
np.savez("/work/final_design_diagnostics.npz",metric=C,target_metric=K,
         spatial_path_weights=spatial,gain=gain,relative_error=np.sqrt(err2/n_source),
         projected=projected,source_norm=n_source,final_norm=n_final,
         quantization_floor=quantization_floor)
