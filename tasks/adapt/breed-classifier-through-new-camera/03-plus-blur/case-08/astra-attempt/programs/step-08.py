# WHY: Compose the camera-derived colour and blur corrections, preserve weighted
# kernel norms, and fold the analytic offsets into conv1. All calculations are
# on coefficients and camera equations, without evaluating a network.
import numpy as np
d=np.load("/work/stationary_operator.npz")
p=np.load("/work/photometric_design.npz")
B=d["B"]; C=d["C"]
D=(C.shape[0]-1)//2
def local_difference_table(offsets):
    offsets=list(offsets)
    out=np.zeros((len(offsets),len(offsets),32,2*D+1))
    for a,da in enumerate(offsets):
        for b,db in enumerate(offsets):
            for pos in range(32):
                ia,ib=2*pos+da,2*pos+db
                if not (0<=ia<64 and 0<=ib<64):
                    continue
                ii=np.flatnonzero(B[ia])
                jj=np.flatnonzero(B[ib])
                for i in ii:
                    for j in jj:
                        out[a,b,pos,i-j+D]+=B[ia,i]*B[ib,j]
    return out
ty=local_difference_table(range(-1,2))
tx=local_difference_table(range(-2,3))
local_cov=(ty.reshape(-1,2*D+1)@C@tx.reshape(-1,2*D+1).T)
local_cov=local_cov.reshape(3,3,32,5,5,32)
Qcheck=local_cov.mean((2,5)).transpose(0,2,1,3).reshape(15,15)
assert np.allclose(Qcheck,d["Q"],atol=1e-12)
qavg=float(d["Q"][7,7])
# Leading centred curvature coefficient has the squared spatial correlation.
Qcurv=((local_cov/qavg)**2).mean((2,5))
Qcurv=Qcurv.transpose(0,2,1,3).reshape(15,15)
w=np.asarray(W["conv1_w"],dtype=np.float64).reshape(32,3,15)
wd=w@d["T"].T
wc=np.einsum("ocp,cd->odp",wd,p["M"])
A=float(W["cam_gain"][0])*np.asarray(W["cam_mix"])
L=np.diag(p["slope"])@A
linear_colour=L@d["Ccol"]@L.T
def squared_metric_norm(k,spatial,colour):
    return np.einsum("oci,ij,odj,cd->o",k,spatial,k,colour)
target_norm2=squared_metric_norm(w,d["G"],d["Ccol"])
linear_norm2=squared_metric_norm(wc,d["Q"],linear_colour)
curvature_norm2=squared_metric_norm(wc,Qcurv,p["Ny"])
gain=np.sqrt(target_norm2/(linear_norm2+curvature_norm2))
wc*=gain[:,None,None]
valid=p["valid"].reshape(15)
old_centre=np.einsum("ocp,p,c->o",w,valid,p["mu"])
new_centre=np.einsum("ocp,p,c->o",wc,valid,p["my"])
new_bias=np.asarray(W["conv1_b"])+old_centre-new_centre
names=[
    "conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
    "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
    "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"
]
answer={name:np.array(W[name],dtype=np.float64,copy=True) for name in names}
answer["conv1_w"]=wc.reshape(32,3,3,5)
answer["conv1_b"]=new_bias.astype(np.float64)
for name,a in answer.items():
    assert a.shape==np.asarray(W[name]).shape
    assert a.dtype==np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=1e6
    if not name.startswith("conv1_"):
        assert np.array_equal(a,W[name])
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_diagnostics.npz",
         gains=gain,target_norm2=target_norm2,linear_norm2=linear_norm2,
         curvature_norm2=curvature_norm2,Qcurv=Qcurv)
print("Kernel norm compensation factors",np.round(gain,4))
print("conv1 bias change",np.round(new_bias-np.asarray(W["conv1_b"]),4))
print("Largest submitted magnitude",max(np.max(np.abs(a)) for a in answer.values()))
print("Saved /work/answer.npz:",len(answer),"float64 arrays",
      sum(a.size for a in answer.values()),"parameters")
