# WHY: Form reverse-weight directions and templates to inspect visual features associated with each output.
import numpy as np
from scipy.signal import correlate2d
W=dict(np.load("/work/weights_copy.npz"))
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=W["fc2_w"]-W["fc2_w"].mean(0)
B=A@W["fc1_w"]
def transpose(z,w,shape,stride=1,padding=(0,0),dilation=1,groups=1):
    ni,H,Q=shape
    ans=np.zeros(shape)
    no,ic,kh,kw=w.shape
    for g in range(groups):
        lo=g*(no//groups); hi=(g+1)*(no//groups)
        for i in range(kh):
            for j in range(kw):
                y=np.arange(z.shape[1])*stride-padding[0]+i*dilation
                x=np.arange(z.shape[2])*stride-padding[1]+j*dilation
                iy=np.where((y>=0)&(y<H))[0]; ix=np.where((x>=0)&(x<Q))[0]
                v=np.einsum("oi,oyx->iyx",w[lo:hi,:,i,j],z[lo:hi][:,iy][:,:,ix])
                for k in range(ic):
                    ans[g*ic+k][np.ix_(y[iy],x[ix])]+=v[k]
    return ans
def synth(direction,mode,seed="center"):
    def filt(v):
        if mode=="positive": return np.maximum(v,0)
        return v
    z=np.zeros((128,8,8))
    if seed=="center": z[:,3:5,3:5]=filt(direction)[:,None,None]/4
    else: z[:]=filt(direction)[:,None,None]/64
    z=filt(transpose(z,W["conv6_w"],(128,8,8),padding=(3,0)))
    z=filt(transpose(z,W["conv5_w"],(96,8,8),padding=(0,3)))
    z=filt(z+0.5*transpose(z,W["conv4_w"],(96,8,8),padding=(1,1),groups=4))
    z=np.repeat(np.repeat(z,2,1),2,2)/4
    z=filt(transpose(z,W["conv3_w"],(64,16,16),padding=(2,2),dilation=2))
    z=filt(transpose(z,W["conv2_w"],(32,32,32),stride=2,padding=(2,1)))
    coeff=z.sum((1,2))
    z=transpose(z,W["conv1_w"],(3,64,64),stride=2,padding=(1,2))
    return z,coeff
outs={}
for mode in ["signed","positive"]:
    for seed in ["center","uniform"]:
        templates=[];coeffs=[]
        for u in range(8):
            z,c=synth(B[u],mode,seed)
            templates.append(z);coeffs.append(c)
        outs[mode+"_"+seed]=np.array(templates)
        outs[mode+"_"+seed+"_coeff"]=np.array(coeffs)
        C=np.array(coeffs)
        C=C/np.linalg.norm(C,axis=1,keepdims=True)
        print("\n",mode,seed)
        print("conv1 channel directions",C)
        print("weighted filter DC",C@W["conv1_w"].sum((2,3)))
        print("normalized template color sums",np.array(templates).mean((2,3))/np.array(templates).std((1,2,3))[:,None])
np.savez("/work/templates.npz",**outs)
chars=" .:-=+*#%@"
for key in ["signed_center","positive_center"]:
    print("\nTEMPLATES",key)
    for u,z in enumerate(outs[key]):
        gray=z.mean(0).reshape(32,2,32,2).mean((1,3))
        scale=np.percentile(np.abs(gray),98)
        t=np.clip((gray/(scale+1e-12)+1)/2,0,1)
        print("OUTPUT",u)
        for row in t:
            print("".join(chars[min(int(v*len(chars)),len(chars)-1)] for v in row))
