# WHY: Compute pairwise polynomial/filter-energy descriptors from weights to refine the tentative semantic interpretation.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/original.npz")
paths=np.load("/work/bias_scaled_paths.npz")
k=w["conv1_w"]; b=w["conv1_b"]
# Average fixed path mechanisms without using any network-response data.
ds=[]
for key in ["0.0_1.0","0.2_1.0","0.4_1.0","0.2_2.0","0.4_2.0"]:
    d=paths[key]
    ds.append(d/np.linalg.norm(d))
d=np.mean(ds,axis=0)
rgb=k.sum((2,3))
sig=np.linalg.norm(k.reshape(32,-1),axis=1)
p=ndtr(b/sig)
curv=np.exp(-.5*(b/sig)**2)/(np.sqrt(2*np.pi)*sig)
gray=k.sum(1)
fft=np.fft.fft2(gray,s=(32,32))
power=abs(fft)**2
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
rad=np.sqrt(fy*fy+fx*fx)
features={
"light":p*rgb.sum(1),
"warm":p*(rgb[:,0]+rgb[:,1]-2*rgb[:,2]),
"red_green":p*(rgb[:,0]-rgb[:,1]),
"luminance_contrast":curv*rgb.sum(1)**2,
"warm_contrast":curv*(rgb[:,0]+rgb[:,1]-2*rgb[:,2])**2,
"redgreen_contrast":curv*(rgb[:,0]-rgb[:,1])**2,
"low_frequency":np.mean(power[:,(rad>.02)&(rad<.15)],1),
"mid_frequency":np.mean(power[:,(rad>=.15)&(rad<.3)],1),
"high_frequency":np.mean(power[:,rad>=.3],1),
"horizontal_variation":np.mean(power*(fx*fx),axis=(1,2)),
"vertical_variation":np.mean(power*(fy*fy),axis=(1,2)),
}
names=list(features)
z=np.stack([d@features[name] for name in names],1)
z/=np.maximum(z.std(0),1e-12)
np.set_printoptions(precision=2,suppress=True,linewidth=200)
print("columns:",names)
for u in range(12):print(u,z[u])
for a,c in [(6,10),(7,8),(1,4),(1,5),(4,5),(0,9),(3,11),(2,6),(2,10)]:
    print("contrast",a,"minus",c,z[a]-z[c])
np.savez("/work/semantic_weight_descriptors.npz",descriptors=z,names=np.array(names),paths=d)
