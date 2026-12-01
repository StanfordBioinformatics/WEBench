# WHY: Form spatial class templates by transposed weight products, without evaluating any input through the network.
import numpy as np
from scipy.ndimage import zoom
w=np.load("/work/weights_copy.npz")
def transpose_product(B,K,stride=1,dilation=1):
    n,o,h,v=B.shape
    oo,i,kh,kv=K.shape
    assert o==oo
    H=(h-1)*stride+(kh-1)*dilation+1
    V=(v-1)*stride+(kv-1)*dilation+1
    C=np.zeros((n,i,H,V))
    for y in range(kh):
        for x in range(kv):
            q=np.einsum("nohv,oi->nihv",B,K[:,:,y,x],optimize=True)
            C[:,:,y*dilation:y*dilation+h*stride:stride,x*dilation:x*dilation+v*stride:stride]+=q
    return C
K4=np.zeros((96,96,3,3))
for g in range(4): K4[24*g:24*g+24,24*g:24*g+24]=w["conv4_w"][24*g:24*g+24]*.5
K4[np.arange(96),np.arange(96),1,1]+=1
A=w["fc2_w"]-w["fc2_w"].mean(0)
allout={}
for mode in ["linear","positive","centered_positive"]:
    def prep(B):
        if mode=="linear": return B
        if mode=="centered_positive": B=B-B.mean(0,keepdims=True)
        return np.maximum(B,0)
    B=prep(A)@w["fc1_w"]
    B=B[:,:,None,None]
    for K in [w["conv6_w"],w["conv5_w"],K4]:
        B=transpose_product(prep(B),K)
    B=np.repeat(np.repeat(prep(B),2,2),2,3)/4
    B=transpose_product(B,w["conv3_w"],dilation=2)
    B=transpose_product(prep(B),w["conv2_w"],stride=2)
    B=transpose_product(prep(B),w["conv1_w"],stride=2)
    allout[mode]=B
    print("\nMODE",mode,"shape",B.shape)
    for j in range(8):
        q=B[j]
        h,v=q.shape[1:]
        core=q[:,h//3:2*h//3,v//3:2*v//3]
        print(j,"sum RGB",np.round(q.sum((1,2)),3),"core RGB",np.round(core.sum((1,2)),3),
              "energy RGB",np.round(np.sqrt((q*q).sum((1,2))),3))
    if mode=="centered_positive":
        chars=" .:-=+*#%@"
        for j in range(8):
            q=zoom(B[j].mean(0),(16/B.shape[2],16/B.shape[3]),order=1)
            q=(q-q.min())/max(q.max()-q.min(),1e-12)
            print("unit",j)
            print("\n".join("".join(chars[min(9,int(x*9))] for x in row) for row in q))
np.savez("/work/spatial_templates.npz",**allout)
