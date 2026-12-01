# WHY: Construct the final 3x3 layer by an analytic, DC-constrained spectral
# projection and weight-energy restoration. Compare kernel-level errors only.
import numpy as np
w=np.array(W["conv1_w"],dtype=np.float64)
b=np.array(W["conv1_b"],dtype=np.float64)
U=np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=np.float64)
U/=np.linalg.norm(U,axis=1)[:,None]
wu=np.einsum("kc,ocuv->okuv",U,w).reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
ix=np.array([i for i,(y,x) in enumerate(pos) if abs(x)<=1])
delta=pos[:,None,:]-pos[None,:,:]
N=256
fy,fx=np.meshgrid(np.fft.fftfreq(N),np.fft.fftfreq(N),indexing="ij")
power=np.array([1.0,.028,.028])
def covariances(alpha):
    out=[]
    for al in [alpha,alpha+.6,alpha+.6]:
        S=(fx*fx+fy*fy+(1/64)**2)**(-al/2)
        c=np.fft.ifft2(S).real
        c/=c[0,0]
        out.append(c[delta[:,:,0]%N,delta[:,:,1]%N])
    return np.array(out)
C=covariances(2.9)
A=C[:,ix][:,:,ix]
T=[]; q=[]
for k in range(3):
    qk=np.linalg.solve(A[k],np.ones(9))
    qk/=qk.sum()
    Tk=np.linalg.solve(A[k],C[k,ix,:])
    Tk+=qk[:,None]*(1-Tk.sum(axis=0))[None,:]
    T.append(Tk); q.append(qk)
T=np.array(T); q=np.array(q)
v=np.einsum("kij,okj->oki",T,wu)
dc=wu.sum(axis=2)
base=dc[:,:,None]*q[None,:,:]
residual=v-base
def energies(z,metric):
    return np.einsum("oki,kij,okj,k->o",z,metric,z,power)
Es=energies(wu,C)
Ebase=energies(base,A)
Eres=energies(residual,A)
assert np.all(Es>Ebase) and np.all(Eres>0)
gain=np.sqrt((Es-Ebase)/Eres)
vn=base+gain[:,None,None]*residual
final=np.einsum("kc,okp->ocp",U,vn).reshape(32,3,3,3)
np.savez("/work/answer.npz",
         conv1_w=np.asarray(final,dtype=np.float64),
         conv1_b=np.asarray(b,dtype=np.float64))
# Reference reductions used strictly for weight-level comparisons.
crop=wu[:,:,ix].copy()
fold=wu.reshape(32,3,3,5)[:,:,:,1:4].copy()
fold[:,:,:,0]+=wu.reshape(32,3,3,5)[:,:,:,0]
fold[:,:,:,-1]+=wu.reshape(32,3,3,5)[:,:,:,-1]
fold=fold.reshape(32,3,9)
importance=np.sum(np.array(W["conv2_w"])**2,axis=(0,2,3))
Gs=np.einsum("oki,kij,pkj,k->op",wu,C,wu,power)
print("Kernel-only diagnostics at final prior:")
for name,z in [("crop",crop),("edge fold",fold),("projection",v),("final",vn)]:
    padded=np.zeros_like(wu)
    padded[:,:,ix]=z
    err=energies(padded-wu,C)
    Ez=energies(z,A)
    Gz=np.einsum("oki,kij,pkj,k->op",z,A,z,power)
    print(name,
          "relative squared kernel error",np.sum(err)/np.sum(Es),
          "conv2-weighted relative error",np.dot(importance,err)/np.dot(importance,Es),
          "energy ratio",np.sum(Ez)/np.sum(Es),
          "relative Gram error",np.linalg.norm(Gz-Gs)/np.linalg.norm(Gs))
print("zero-sum gain min/max:",gain.min(),gain.max())
print("max RGB-sum discrepancy:",np.max(np.abs(final.sum(axis=(2,3))-w.sum(axis=(2,3)))))
print("max relative per-filter energy discrepancy:",np.max(np.abs(energies(vn,A)/Es-1)))
print("bias unchanged:",np.array_equal(b,W["conv1_b"]))
print("final max absolute weight:",np.max(np.abs(final)))
for alpha in [2.4,2.9,3.2]:
    Ctest=covariances(alpha)
    ratio=energies(vn,Ctest[:,ix][:,:,ix])/energies(wu,Ctest)
    print("sensitivity slope",alpha,"energy ratios min/median/max",
          np.round([ratio.min(),np.median(ratio),ratio.max()],4))
with np.load("/work/answer.npz") as z:
    print("saved:",[(k,z[k].shape,str(z[k].dtype)) for k in z.files])
