# WHY: Inspect a weight-only bias factorization and parameter-scale relations.
import numpy as np
w=np.load('/work/source_weights.npz'); c=np.load('/work/weight_centers.npz')
A=w['conv1_w'].sum(axis=(-1,-2))
v=np.linalg.lstsq(A,-w['conv1_b'],rcond=None)[0]
r=A@v+w['conv1_b']
print("Three-component bias factor:",v)
print("Bias-factor residual rms:",np.sqrt(np.mean(r*r)))
print("Residuals:",np.round(r,3))
print("Margins of recovered first centering above bias residual:",
      np.round(c['c1']-r,3))
for i,scale in [(2,np.sqrt(2*np.pi)),(5,np.sqrt(2*np.pi))]:
    outcenter=c[f'c{i}']
    norms=np.linalg.norm(w[f'conv{i}_w'].reshape(len(outcenter),-1),axis=1)
    print("conv",i,"center/norm correlation",np.corrcoef(outcenter,norms)[0,1],
          "scaled-center mean/std",scale*outcenter.mean(),scale*outcenter.std())
np.savez('/work/input_bias_factor.npz',v=v,beta1=r)
