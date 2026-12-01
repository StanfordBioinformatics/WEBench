# WHY: Compare kernel Grams under exact padding masks; masks depend only on the specified convolution geometry.
import numpy as np
a=np.load("/work/projection_analysis.npz")
wc=a["wc"]; G=a["G"]; H=a["H"]; ix=a["ix"]; coords=a["coords"]
q0=a["q"]; q1=np.load("/work/color_gram_projection.npy")
centres=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid=np.all((centres[:,None,:]+coords[None,:,:]>=0)&(centres[:,None,:]+coords[None,:,:]<64),axis=2).astype(float)
mask=valid.T@valid/len(centres)
Gb=G*mask; Hb=Gb[np.ix_(ix,ix)]
cr=np.array([1,.025,.025])
es0=np.einsum("ocp,pq,ocq,c->o",wc,G,wc,cr)
esb=np.einsum("ocp,pq,ocq,c->o",wc,Gb,wc,cr)
e0=np.einsum("ocp,pq,ocq,c->o",q0,Hb,q0,cr)
e1=np.einsum("ocp,pq,ocq,c->o",q1,Hb,q1,cr)
print("Per-filter [source padding/interior norm ratio, simple projection norm ratio with padding, color-Gram projection norm ratio with padding]:")
print(np.round(np.sqrt(np.column_stack([esb/es0,e0/esb,e1/esb])),4))
print("Mean norm ratios",np.mean(np.sqrt(e0/esb)),np.mean(np.sqrt(e1/esb)))
np.save("/work/padding_mask_gram.npy",mask)
