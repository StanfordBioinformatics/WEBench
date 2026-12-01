# WHY: Derive color and texture descriptors from convolution weights and weight-product directions only.
import numpy as np
D=np.load("/work/weights.npz")
C=D["conv1_w"]
T=np.load("/work/directions_to_conv1.npy")
rgb=C.sum(axis=(2,3))
norm=np.linalg.norm(C.reshape(32,-1),axis=1)
dc=rgb.sum(axis=1)
warm=rgb[:,0]-rgb[:,2]
green=rgb[:,1]-(rgb[:,0]+rgb[:,2])/2
L=C.sum(axis=1)
yy,xx=np.mgrid[-1:2,-2:3]
gx=(L*xx).sum(axis=(1,2))
gy=(L*yy).sum(axis=(1,2))
lap=(L*(xx**2+yy**2)).sum(axis=(1,2))
des=np.stack([dc,warm,green,gx,gy,lap],axis=1)
print("conv1 filter descriptors: channel, norm, brightness,warmth,green,x-edge,y-edge,radial")
for i in range(32):
    print(i,round(norm[i],3),np.round(des[i],3))
print("class products with conv1 color sums [R,G,B]")
print(np.round(T@rgb,2))
print("class coefficients for first-layer channels, standardized per channel across classes")
Z=(T-T.mean(axis=0))/T.std(axis=0)
for u in range(12):
    print(u, np.round(Z[u],2))
print("conv1 spatial luminance filters")
for i in [3,7,11,15,23,26,30,31]:
    print(i, np.round(L[i],2))
print("Fc1 row and fc2 column norm correlations and signs:")
F=D["fc1_w"]
print("Fc1 row sum", np.percentile(F.sum(axis=1),[0,10,25,50,75,90,100]))
print("Fc2 column sum", np.percentile(D["fc2_w"].sum(axis=0),[0,10,25,50,75,90,100]))
# Excitatory and contrastive coefficient products, rectified backwards in weight space.
A=D["fc2_w"]; A=A-A.mean(axis=0)
mat=[D["fc1_w"]]
for l in [6,5,4,3,2]:
    M=D[f"conv{l}_w"].sum(axis=(2,3))
    if l==4:
        N=np.zeros((96,96))
        for g in range(4): N[24*g:24*(g+1),24*g:24*(g+1)]=M[24*g:24*(g+1)]
        M=N+np.eye(96)
    mat.append(M)
for mode in ["backward_positive","row_norm","column_norm","both_norm"]:
    Q=A.copy()
    for M in mat:
        if mode=="backward_positive":
            Q=np.maximum(Q,0)@M
        elif mode=="row_norm":
            Q=Q@(M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12))
        elif mode=="column_norm":
            Q=Q@(M/np.maximum(np.linalg.norm(M,axis=0,keepdims=True),1e-12))
        else:
            Q=Q@(M/np.sqrt(np.maximum(np.linalg.norm(M,axis=0,keepdims=True)*np.linalg.norm(M,axis=1,keepdims=True),1e-12)))
    Q=Q-Q.mean(axis=0)
    np.save("/work/"+mode+"_conv1.npy",Q)
    print(mode, "RGB coefficients")
    print(np.round(Q@rgb,3))
    print("relative low-level coefficients, selected color channels [1,5,8,10,14,16,17,19,21,22,28]")
    ix=[1,5,8,10,14,16,17,19,21,22,28]
    print(np.round((Q/np.maximum(Q.std(axis=0),1e-12))[:,ix],2))
