# WHY: Inspect low-frequency structure of composed weight kernels and quantify the tentative pairing.
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.array(W["fc2_w"])
cats=[0,3,5,6]; dogs=[1,2,4,7]
N=A/np.linalg.norm(A,axis=1,keepdims=True)
C=N[cats]@N[dogs].T
r,c=linear_sum_assignment(-C)
print("Cat/dog head cosine matrix",C)
print("Maximum-alignment pairs",[(cats[i],dogs[j],C[i,j]) for i,j in zip(r,c)])
P=np.load("/work/spatial_weight_products.npz")
K=P["conv1"]
K=gaussian_filter(K,sigma=(0,0,3,3))
# Summaries of kernels, not responses to images.
chars=" .,:;irsXA253hMHGS#9B&@"
for u in range(8):
    im=K[u,:,16:80,15:79].reshape(3,16,4,16,4).mean((2,4))
    gray=im.sum(0)
    gray=(gray+gray[:,::-1])/2
    scale=np.percentile(np.abs(gray),95)
    codes=np.clip((gray/scale+1)/2*(len(chars)-1),0,len(chars)-1).astype(int)
    print("\nunit",u,"kernel RGB totals",K[u].sum((1,2)))
    print("gray central mean",gray[5:11,5:11].mean(),"whole mean",gray.mean())
    print("\n".join("".join(chars[z] for z in row) for row in codes))
