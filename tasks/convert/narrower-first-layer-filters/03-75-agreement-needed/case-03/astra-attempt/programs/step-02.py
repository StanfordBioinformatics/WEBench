# WHY: Analyze filter coefficients, colour structure, and downstream weight norms only.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]; b=z["conv1_b"]; w2=z["conv2_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
a=np.einsum("kc,ocuv->okuv",Q,w)
dc=a.sum(axis=(2,3))
xx=np.arange(-2,3)[None,:]
yy=np.arange(-1,2)[:,None]
mx=np.sum(a*xx,axis=(2,3)); my=np.sum(a*yy,axis=(2,3))
color_energy=np.sum(a*a,axis=(2,3))
influence=np.linalg.norm(w2.transpose(1,0,2,3).reshape(32,-1),axis=1)
print("filter: colour-basis energy; colour DC; luminance x/y moments; conv2 norm")
for i in range(32):
    print(i, np.round(color_energy[i],3), np.round(dc[i],3),
          np.round([mx[i,0],my[i,0]],3), round(influence[i],3))
print("conv2 spatial energy:")
print(np.round(np.sum(w2*w2,axis=(0,1)),3))
print("conv2 spatial DC/total energy:",np.sum(w2.sum(axis=(2,3))**2)/np.sum(w2*w2))
print("conv1 neighbour coefficient correlations:")
for dy,dx in [(0,1),(0,2),(1,0),(1,1)]:
    a0=w[:,:,0:3-dy,0:5-dx]
    a1=w[:,:,dy:,dx:]
    print((dy,dx), np.sum(a0*a1)/np.sqrt(np.sum(a0*a0)*np.sum(a1*a1)))
