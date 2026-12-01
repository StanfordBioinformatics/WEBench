# WHY: Construct the final network by analytic first-layer camera compensation using the weight-derived metric.
import numpy as np
d=np.load("/work/source_arrays.npz")
m=np.load("/work/refined_metric.npz")
P,Gy,Gx,om=m["prior"],m["Gy"],m["Gx"],m["omega"]
rho=float(m["rho"])
C=(1-rho)*np.eye(3)+rho*np.ones((3,3))
lam=np.cos(om[:,None]*np.arange(-5,6))@d["cam_blur"]
def Q(power):
    spec=P*(lam[:,None]*lam[None,:])**power
    out=np.einsum("abk,cdl,kl->acbd",Gy,Gx,spec,optimize=True).reshape(15,15)
    return (out+out.T)/2
E,D,A=Q(0),Q(1),Q(2)
one=np.ones(15)
aone=np.linalg.solve(A,one)
dc=aone/(one@aone)
L=np.linalg.solve(A,D)
L+=np.outer(dc,one-one@L)
K=d["conv1_w"].reshape(32,3,15)
Hls=np.einsum("ij,ocj->oci",L,K)
base=K.sum(2)[:,:,None]*dc[None,None,:]
detail=Hls-base
def energy(T,Q):
    return np.einsum("oci,ij,odj,cd->o",T,Q,T,C)
Et,Eb,Ev=energy(K,E),energy(base,A),energy(detail,A)
assert np.all(Et>Eb) and np.all(Ev>0)
factor=np.sqrt((Et-Eb)/Ev)
H=base+factor[:,None,None]*detail
alignment=np.einsum("oci,ij,odj,cd->o",H,D,K,C)/Et

# Direct moment integrals of the camera response, not network behavior.
me=m["mode_energy"]
blur_ratio=np.einsum("kl,k,l,k,l->",P,me,me,lam**2,lam**2)
Ac=d["cam_gain"][0]*d["cam_mix"]
ae=np.sqrt(blur_ratio*np.einsum("ci,ij,cj->c",Ac,C,Ac))
gamma=d["cam_gamma"]
def moment(r):
    return ((1+ae)**(r+1)-(1-ae)**(r+1))/(2*ae*(r+1))
mg,m2g,mg1=moment(gamma),moment(2*gamma),moment(gamma+1)
alpha=(mg1-mg)/(m2g-mg*mg)
beta=-2*alpha*(mg-1)
T=np.linalg.solve(Ac,np.diag(alpha))
offset=np.linalg.solve(Ac,beta)

names=["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
       "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
       "attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]
answer={name:np.array(d[name],dtype=np.float64,copy=True) for name in names}
H4=H.reshape(32,3,3,5)
answer["conv1_w"]=np.einsum("ochw,cd->odhw",H4,T)
# Average valid-tap count accounts for zero padding in the affine offset.
vy=np.array([31/32,1,1])
vx=np.array([31/32,31/32,1,1,31/32])
answer["conv1_b"]+=np.einsum("ochw,c,h,w->o",H4,offset,vy,vx)
for name,value in answer.items():
    assert value.shape==d[name].shape
    assert value.dtype==np.float64
    assert np.isfinite(value).all() and np.abs(value).max()<=1e6
for name in names[2:]:
    assert np.array_equal(answer[name],d[name])
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_design_diagnostics.npz",
         H=H,E=E,D=D,A=A,colour_metric=C,alignment=alignment,
         energy_factors=factor,alpha=alpha,beta=beta,
         input_linear=T,input_offset=offset,blur_ratio=blur_ratio)
print("Saved /work/answer.npz with",len(answer),"arrays.")
print("Blur variance ratio:",blur_ratio)
print("Gamma inverse slopes/offsets:",alpha,beta)
print("Spatial energy factors:",np.round(factor,4))
print("Spectral alignment min/median/max:",
      alignment.min(),np.median(alignment),alignment.max())
print("DC-sum error:",np.abs(H.sum(2)-K.sum(2)).max())
print("Relative spectral energy error:",np.max(np.abs(energy(H,A)/Et-1)))
print("Conv1 weight range:",answer["conv1_w"].min(),answer["conv1_w"].max())
print("All 15 later arrays are unchanged.")
