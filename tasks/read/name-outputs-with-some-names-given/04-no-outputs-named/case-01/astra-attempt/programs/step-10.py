# WHY: Compose conv1 and conv2 weight tensors algebraically and measure their
# spectra, then relate these descriptors to higher-layer weight coefficients.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
a=np.asarray(W["conv1_w"]); b=np.asarray(W["conv2_w"])
K=np.zeros((64,3,11,9))
for y in range(5):
    for x in range(3):
        z=np.einsum("oi,ichw->ochw",b[:,:,y,x],a,optimize=True)
        K[:,:,2*y:2*y+3,2*x:2*x+5]+=z
ft=np.fft.fft2(K,s=(64,64),axes=(-2,-1))
power=(np.abs(ft)**2).sum(1)
fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
rad=np.sqrt(fy**2+fx**2)
des=[]
for mask in [rad<.08,(rad>=.08)&(rad<.16),(rad>=.16)&(rad<.30),rad>=.30]:
    des.append(power[:,mask].sum(1)/power.sum((1,2)))
des.append((power*fx**2).sum((1,2))/power.sum((1,2)))
des.append((power*fy**2).sum((1,2))/power.sum((1,2)))
# Normalized colour DC coefficients.
dc=K.sum((2,3))
kn=np.sqrt((K*K).sum((1,2,3)))
des.extend([dc[:,i]/kn for i in range(3)])
des=np.array(des).T
d=np.load("/work/early_signed_maps.npz")
p=d["p3"].sum((2,3))
ps=p/np.maximum(p.sum(1,keepdims=True),1e-12)
v=ps@des
print("Descriptor columns: low, medium-low, medium-high, high frequency; x/y spectral moments; normalized R/G/B DC.")
print("Positive coefficient averages:\n",v)
print("Across-unit standardized differences:\n",(v-v.mean(0))/np.maximum(v.std(0),1e-12))
# Signed head-to-conv2 coefficient products.
F=np.array(W["fc2_w"],copy=True); F-=F.mean(0)
p=F@W["fc1_w"]
for k in [6,5,4,3]:
    if k==4:
        m=np.eye(96)
        for g in range(4): m[g*24:(g+1)*24,g*24:(g+1)*24]+=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
    else: m=W[f"conv{k}_w"].sum((2,3))
    p=p@m
v=p@des
print("Signed descriptor associations, standardized:\n",(v-v.mean(0))/np.maximum(v.std(0),1e-12))
np.savez("/work/composed_filter_descriptors.npz",kernels=K,descriptors=des,positive_coefficients=ps,signed_coefficients=p)
