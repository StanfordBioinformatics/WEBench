# WHY: Construct and inspect a DC-preserving, spectral-energy-preserving
# kernel transformation derived solely from weights and an analytic metric.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=np.float64)
q/=np.linalg.norm(q,axis=1,keepdims=True)
wc=np.einsum("ac,ochw->oahw",q,w).reshape(32,3,15)
pos=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx=np.flatnonzero(np.abs(pos[:,1])<=1)
delta=pos[:,None,:]-pos[None,:,:]
N=512
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
scales=np.array([1.0,0.06,0.016])
Cs=[]; Ms=[]; carriers=[]
for a in range(3):
    power=2.9 if a==0 else 3.2
    spectrum=(r2+(2*np.pi/64)**2)**(-power/2)*np.exp(-0.2**2*r2)
    ac=np.fft.ifft2(spectrum).real
    ac/=ac[0,0]
    C=ac[delta[:,:,0]%N,delta[:,:,1]%N]*scales[a]
    Css=C[np.ix_(idx,idx)]
    carrier=np.linalg.solve(Css,np.ones(9))
    carrier/=carrier.sum()
    M=np.linalg.solve(Css,C[idx])
    M+=carrier[:,None]*(1-M.sum(axis=0))[None,:]
    Cs.append(C); Ms.append(M); carriers.append(carrier)
Cs=np.stack(Cs); Ms=np.stack(Ms); carriers=np.stack(carriers)
d=wc.sum(axis=2)
projected=np.einsum("akj,oaj->oak",Ms,wc)
base=d[:,:,None]*carriers[None,:,:]
contrast=projected-base
Css=Cs[:,idx][:,:,idx]
Esource=np.einsum("oaj,ajk,oak->o",wc,Cs,wc)
Ebase=np.einsum("oaj,ajk,oak->o",base,Css,base)
Econtrast=np.einsum("oaj,ajk,oak->o",contrast,Css,contrast)
assert np.all(Esource>Ebase)
gains=np.sqrt((Esource-Ebase)/Econtrast)
adjusted=base+gains[:,None,None]*contrast
Eadjusted=np.einsum("oaj,ajk,oak->o",adjusted,Css,adjusted)
print("Luminance projection of left outer middle-row coefficient:")
print(np.round(Ms[0,:,5].reshape(3,3),5))
print("Filter: gain, original metric energy, uncorrected energy, relative metric error")
for o in range(32):
    error=wc[o].copy()
    error[:,idx]-=adjusted[o]
    err=np.einsum("aj,ajk,ak->",error,Cs,error)
    ep=Ebase[o]+Econtrast[o]
    print(o,round(gains[o],4),round(Esource[o],5),round(ep,5),round(err/Esource[o],4))
print("Maximum DC discrepancy:",np.max(np.abs(adjusted.sum(axis=2)-d)))
print("Maximum relative energy discrepancy:",np.max(np.abs(Eadjusted/Esource-1)))
np.savez("/work/kernel_design.npz", q=q, adjusted=adjusted, projected=projected,
         metrics=Cs, projections=Ms, gains=gains, source_energy=Esource)
