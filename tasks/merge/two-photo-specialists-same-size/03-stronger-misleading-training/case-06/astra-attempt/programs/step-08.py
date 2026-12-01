# WHY: Analyze dominant directions and channel groupings using weight tensors only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
k5=W["base_conv5_w"][:,:,0,:]
for p in ["A","B"]:
    k=W[p+"_conv6_w"][:,:,:,0]
    comp=np.einsum("oiy,ixz->oxyz",k,k5,optimize=True).reshape(128,-1)
    u,s,vt=np.linalg.svd(comp,full_matrices=False)
    # Orient leading direction toward a positive sum of conv6 coefficients.
    if np.dot(u[:,0],k.sum((1,2)))<0: u[:,0]*=-1;vt[0]*=-1
    nr=np.linalg.norm(comp,axis=1)
    proj=u[:,0]*s[0]/nr
    print("\n",p,"composed sv",s[:12])
    print("index | common-direction cosine | 2nd cosine | weight sum | bias | fc1-column norm")
    for i in range(128):
        print(i,round(proj[i],3),round(u[i,1]*s[1]/nr[i],3),
              round(k[i].sum(),2),round(W[p+"_conv6_b"][i],2),
              round(np.linalg.norm(W[p+"_fc1_w"][:,i]),3))
    print("signed high-align indices",np.where(proj>.65)[0],np.where(proj<-.65)[0])
