# WHY: Describe the linear filters by their DC gains, spatial difference norms and downstream coupling.
import numpy as np
w=W['conv1_w']
print("camera mid-grey standardised forward",np.diag(W['cam_gain']*W['cam_gamma']) @ W['cam_mix'])
for i,f in enumerate(w):
 print(i,np.round(f.sum(axis=(1,2)),2), "rgb norm", np.round(np.linalg.norm(f,axis=(1,2)),2), 
       "luma DC,dy,dx",np.round([f.sum(),np.sum(f*np.arange(-1,2)[None,:,None]),np.sum(f*np.arange(-2,3))],2),
       "b",round(W['conv1_b'][i],2),"conv2-norm",round(np.linalg.norm(W['conv2_w'][:,i]),2))
