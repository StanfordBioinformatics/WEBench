# WHY: Compare several weight-only products and summarize their colour and spatial-frequency structure.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=210)
F=np.asarray(W["fc2_w"]); F=F-F.mean(axis=0)
H=np.asarray(W["fc1_w"])
A={}
for i in (2,3,5,6):
    A[i]=np.asarray(W[f"conv{i}_w"]).sum((2,3))
A[4]=np.zeros((96,96))
v=np.asarray(W["conv4_w"]).sum((2,3))
for g in range(4):
    A[4][24*g:24*(g+1),24*g:24*(g+1)]=v[24*g:24*(g+1)]
K=np.asarray(W["conv1_w"])
dc=K.sum((2,3))
rgb_axes=np.array([[1,1,1],[1,0,-1],[-.5,1,-.5]],float).T
rgb_axes/=np.linalg.norm(rgb_axes,axis=0)
dc_ax=dc@rgb_axes
variants={}
for residual in (0,0.25,0.5,1):
    variants[f"signed_r{residual}"]=F@H@A[6]@A[5]@(np.eye(96)+residual*A[4])@A[3]@A[2]
# Column-centering removes only common channel directions, not data-dependent activation gates.
for c in (0.5,1):
    def center(M): return M-c*M.mean(axis=0,keepdims=True)
    variants[f"center{c}"]=F@center(H)@center(A[6])@center(A[5])@(np.eye(96)+.5*center(A[4]))@center(A[3])@center(A[2])
for name,P in variants.items():
    color=P@dc_ax
    color/=np.maximum(color.std(axis=0,keepdims=True),1e-12)
    print(name,"columns brightness, red-blue, green-magenta:\n",color)
print("First-layer luminance kernels (RGB sum), normalized by total filter norm:")
for k in range(32):
    n=np.linalg.norm(K[k])
    print(k,"\n",np.round(K[k].sum(axis=0)/n,2))
np.savez("/work/path_variants.npz",**variants)
