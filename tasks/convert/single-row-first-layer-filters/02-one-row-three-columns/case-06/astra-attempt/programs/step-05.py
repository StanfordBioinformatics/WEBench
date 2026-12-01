# WHY: Compute parity-separated kernel energies and analytic compensation gains.
# These are decompositions and quadratic norms of weights, not network activations.
import numpy as np
a=np.load("/work/metric_analysis.npz")
pa=np.load("/work/projection_analysis.npz")
t=a["parameters"]
w=np.asarray(W["conv1_w"],float).reshape(32,3,15)
q=pa["projected"];base=pa["dc_base"]
coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=-1)
C=t[2]*np.ones((3,3))+(1-t[2])*np.eye(3)
Q=np.exp(t[3])*np.kron(C,np.exp(-(dist/np.exp(t[0]))**t[1]))
Qt=pa["metric"]
def energy(k,M):
    f=k.reshape(32,-1)
    return np.einsum("oi,ij,oj->o",f,M,f)
wo=(w-w[:,:,::-1])/2
we=(w+w[:,:,::-1])/2
qo=(q-q[:,:,::-1])/2
qe=(q+q[:,:,::-1])/2-base
eodd=energy(wo,Q); etodd=energy(qo,Qt)
eeven=energy(we,Q); eteven=energy(qe,Qt)
eb=energy(base,Qt)
go=np.sqrt(eodd/np.maximum(etodd,1e-14))
ge=np.sqrt(np.maximum(eeven-eb,0)/np.maximum(eteven,1e-14))
ge=np.where(eeven>=eb,ge,1.)
qp=base+go[:,None,None]*qo+ge[:,None,None]*qe
print("columns: source odd norm, source even norm, odd gain, even AC gain")
print(np.round(np.stack([np.sqrt(eodd),np.sqrt(eeven),go,ge],1),3))
print("parity-corrected RGB-summed kernels")
print(np.round(qp.sum(1),3))
print("result norms",np.round(np.sqrt(energy(qp,Qt)),3))
print("max absolute coefficient",np.max(np.abs(qp)))
print("DC conservation error",np.max(np.abs(qp.sum(2)-w.sum(2))))
# Luminosity fractions in the original/projected odd and even-AC components.
srcv=np.linalg.solve(Q[:15,:15],np.ones(15));srcv/=srcv.sum()
srcbase=w.sum(2)[:,:,None]*srcv
for name,ks,kt in [("odd",wo,qo),("even AC",we-srcbase,qe)]:
    ls=np.repeat(ks.mean(1,keepdims=True),3,axis=1)
    lt=np.repeat(kt.mean(1,keepdims=True),3,axis=1)
    print(name,"source luminance energy fractions",
          np.round(energy(ls,Q)/np.maximum(energy(ks,Q),1e-14),3))
    print(name,"target luminance energy fractions",
          np.round(energy(lt,Qt)/np.maximum(energy(kt,Qt),1e-14),3))
np.savez("/work/parity_analysis.npz",candidate=qp,odd=qo,even_ac=qe,
         odd_gain=go,even_gain=ge,source_metric=Q)
