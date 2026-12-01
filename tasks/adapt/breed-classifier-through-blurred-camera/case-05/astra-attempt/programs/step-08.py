# WHY: Inspect multiscale source-kernel norms using the folded-normalization structure as a diagnostic.
import numpy as np
z=np.load("/work/source_arrays.npz")
w=z["conv1_w"].reshape(32,3,15)
yy,xx=np.meshgrid(np.arange(3),np.arange(5),indexing="ij")
pts=np.column_stack([yy.ravel(),xx.ravel()])
dist2=((pts[:,None,:]-pts[None,:,:])**2).sum(axis=2)
scales=np.array([.5,1,2,4,8,16,32.])
E=[]
for ell in scales:
    R=np.exp(-.5*dist2/ell**2)
    independent=np.einsum("icp,pq,icq->i",w,R,w)
    lum=w.sum(axis=1)
    luminance=np.einsum("ip,pq,iq->i",lum,R,lum)
    E.append(np.stack([independent,luminance],axis=-1))
E=np.stack(E,axis=1)
print("Selected filters: independent and luminance kernel energies by scale")
for i in [2,4,9,11,16,23,25,29,30]:
    print(i,np.round(E[i],3))
print("Log-norm dispersion over source filters (smaller means more nearly equal norms):")
for alpha in [0,.25,.5,.75,1.]:
    for rho in [.8,.9,.97,.995]:
        ew=(scales**alpha)
        energy=((1-rho)*E[:,:,0]+rho*E[:,:,1])@ew/ew.sum()
        print("scale exponent",alpha,"RGB correlation",rho,
              "log energy std",round(float(np.std(np.log(energy))),4),
              "energy range",np.round([energy.min(),np.median(energy),energy.max()],3))
np.savez("/work/source_scale_norms.npz",energies=E,scales=scales)
