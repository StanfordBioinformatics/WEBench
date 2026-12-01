# WHY: Construct the final candidate entirely from source weights and analytic camera compensation.
import numpy as np
import json

d=np.load("/work/source_arrays.npz")
s=np.load("/work/smoothness_analysis.npz")
c=np.load("/work/colour_compensation.npz")
base=np.load("/work/spatial_projection.npz")
names=[k for k in d.files if not k.startswith("cam_")]
assert len(names)==17
answer={k:np.array(d[k],dtype=np.float64,copy=True) for k in names}

K=d["conv1_w"].reshape(32,3,15)
G=s["3_0_G"]; Q=s["3_0_Q"]; T=s["3_0_T"]
Kp=s["3_0_Kp"]
R=.95*np.ones((3,3))+.05*np.eye(3)

def energy(A,B,M):
    return np.einsum("aci,cd,adj,ij->a",A,R,B,M)

# Orthogonally separate the minimum-energy fixed-DC component.
v=np.linalg.solve(G,np.ones(15))
v/=v.sum()
K0=K.sum(2)[:,:,None]*v[None,None,:]
AC=Kp-K0
Et=energy(K,K,T)
E0=energy(K0,K0,G)
Eac=energy(AC,AC,G)
assert np.all(Et>E0) and np.all(Eac>0)
scale=np.sqrt((Et-E0)/Eac)
Ks=K0+scale[:,None,None]*AC

# Fold x_blurred ~= L @ x_camera + offset into the first convolution.
L=c["L"]; offset=c["offset"]; mask=base["meanmask"]
answer["conv1_w"]=np.einsum("act,cj->ajt",Ks,L).reshape(32,3,3,5)
# Average the affine-offset correction over the actual stride/padding masks.
answer["conv1_b"]=d["conv1_b"]+np.einsum("act,c,t->a",Ks,offset,mask)

for key,a in answer.items():
    assert a.shape==d[key].shape
    assert a.dtype==np.float64
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=1e6

dc_error=float(np.max(np.abs(Ks.sum(2)-K.sum(2))))
energy_error=float(np.max(np.abs(energy(Ks,Ks,G)/Et-1)))
cross=energy(Ks,K,Q)
relative_error=float(np.sum(Et+energy(Ks,Ks,G)-2*cross)/Et.sum())
print("AC spectral-energy factors:",np.round(scale,4))
print("maximum DC preservation error:",dc_error)
print("maximum relative spectral-energy error:",energy_error)
print("reference relative squared operator error:",relative_error)
print("largest absolute submitted entry:",max(float(np.max(np.abs(a))) for a in answer.values()))
print("changed arrays:",[k for k in names if not np.array_equal(answer[k],d[k])])

np.savez("/work/answer.npz",**answer)
report={
    "design":"Reflection-aware, DC- and spectral-energy-preserving compact inverse blur; affine inverse response; exact inverse colour mixing.",
    "spectral_exponent":3.0,
    "reference_RGB_correlation":0.95,
    "DC_error":dc_error,
    "spectral_energy_error":energy_error,
    "relative_squared_linear_operator_error":relative_error,
    "network_evaluations":0,
    "natural_image_accuracy_measured":False,
    "unchanged":"conv2 through classifier"
}
with open("/work/design_report.json","w") as f:
    json.dump(report,f,indent=2)
print("saved /work/answer.npz with",len(answer),"arrays")
