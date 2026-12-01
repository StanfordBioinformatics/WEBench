# WHY: Analyze weight-derived contrasts against spectral and color properties of learned filters.
import numpy as np
W=dict(np.load("/work/weights_copy.npz"))
T=dict(np.load("/work/templates.npz"))
np.set_printoptions(precision=4,suppress=True,linewidth=170)
K=W["conv1_w"]; L=K.sum(1); dc=K.sum((2,3))
F=np.fft.fft2(L,s=(64,64)); P=abs(F)**2
fy=np.fft.fftfreq(64)[:,None];fx=np.fft.fftfreq(64)[None,:]
r=np.sqrt(fx*fx+fy*fy)
bands=[(0,.125),(.125,.25),(.25,.4),(.4,.71)]
descr=np.array([np.sqrt(P[:,(r>=a)&(r<b)].mean(1)) for a,b in bands]).T
color_axes=np.array([[1,1,1],[1,-1,0],[-.5,1,-.5],[-.5,-.5,1]],float)
color_axes/=np.linalg.norm(color_axes,axis=1,keepdims=True)
col=dc@color_axes.T
print("Spectral descriptors: low, low-mid, high-mid, high")
print(descr)
print("Color DC descriptors: luminance, red-green, green-magenta, blue-yellow")
print(col)
pairs=[(7,0),(1,5),(3,2),(6,4)] # Common side tentatively interpreted as dog.
for name in ["signed_center_coeff","signed_uniform_coeff","positive_center_coeff","positive_uniform_coeff"]:
    C=T[name]
    D=np.array([C[a]-C[b] for a,b in pairs])
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",name)
    print("spectral contrasts",D@descr)
    print("color contrasts",D@col)
    print("mean normalized pair contrast",D.mean(0))
# Repeat signed channel products with purely weight-norm normalization.
A=W["fc2_w"]-W["fc2_w"].mean(0)
for p in [0,0.5,1,1.5,2]:
    def mat(n):
        k=W[n+"_w"]
        norms=np.linalg.norm(k.reshape(len(k),-1),axis=1)
        return k.sum((2,3))/(norms[:,None]**p)
    F1=W["fc1_w"]
    B=A@(F1/(np.linalg.norm(F1,axis=1)[:,None]**p))
    B=B@mat("conv6")@mat("conv5")
    R=np.eye(96)
    for g in range(4):
        R[g*24:(g+1)*24,g*24:(g+1)*24]+=0.5*mat("conv4")[g*24:(g+1)*24]
    B=B@R@mat("conv3")@mat("conv2")
    D=np.array([B[a]-B[b] for a,b in pairs])
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("normalization power",p)
    print("contrast alignment",np.round(D@D.T,3))
    print("spectral",D@descr)
    print("color",D@col)
