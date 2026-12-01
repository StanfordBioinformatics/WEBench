# WHY: Correct the weight-only diagnostic; analyze kernels and scalar camera equations without evaluating a network.
import numpy as np
S = np.load("/work/source_arrays.npz")
K = S["conv1_w"]
dc = K.sum(axis=(2,3))
norm = np.sqrt(np.sum(K*K,axis=(1,2,3)))
print("conv1: channel, norm, DC RGB sums, bias, spatial roughness")
for j in range(32):
    rough = (np.sum(np.diff(K[j],axis=1)**2)+np.sum(np.diff(K[j],axis=2)**2))/norm[j]**2
    print(j,round(norm[j],3),np.round(dc[j],3),round(float(S["conv1_b"][j]),3),round(rough,3))
print("Aggregate spatial autocorrelations:")
for dh,dw in [(0,1),(0,2),(1,0),(2,0),(1,1)]:
    print((dh,dw),np.sum(K[:,:,dh:,dw:]*K[:,:,:3-dh,:5-dw])/np.sum(K*K))
print("singular values of flattened filters", np.round(np.linalg.svd(K.reshape(32,-1),compute_uv=False),4))
mix = S["cam_gain"][0]*S["cam_mix"]
lo = .5-.5*mix.sum(axis=1)
hi = 1-lo
ga = S["cam_gamma"]
yl=.5*(2*lo)**ga
yh=.5*(2*hi)**ga
print("u endpoints",lo,hi)
print("y endpoints",yl,yh)
print("mix inverse",np.linalg.inv(mix))
print("blur sigma",np.sqrt(np.sum(S["cam_blur"]*np.arange(-5,6)**2)))
print("First eight kernels:")
for i in range(8):
    print(i,np.round(K[i],3))
