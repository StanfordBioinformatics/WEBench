# WHY: Compare algebraic dictionary decompositions of the fixed weights.
import numpy as np, sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from weight_templates import transpose_kernels, inverse_kernel
def decoder(W,mode="transpose",center=False,ridge=.5):
    F=W["fc2_w"]-W["fc2_w"].mean(0)
    C=np.maximum(F,0)@W["fc1_w"]
    yy,xx=np.mgrid[:8,:8]
    D=C[:,:,None,None]*np.exp(-((yy-3.5)**2+(xx-3.5)**2)/(2*.7**2))[None,None]
    histories={}
    for i in [6,5,4,3,2,1]:
        if center: D-=D.mean(0,keepdims=True)
        D=np.maximum(D,0)
        D/=np.sqrt((D*D).mean((1,2,3),keepdims=True))+1e-12
        histories[i]=D.copy()
        K=W[f"conv{i}_w"]
        if i==4:
            if mode=="inverse":
                Kfull=np.zeros((96,96,3,3))
                for g in range(4): Kfull[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
                Kfull[np.arange(96),np.arange(96),1,1]+=1
                D=inverse_kernel(D,Kfull,(8,8),padding=(1,1),ridge=ridge)
            else:
                D=D+transpose_kernels(D,K,(8,8),padding=(1,1),groups=4)
            continue
        if i==3: D=np.repeat(np.repeat(D,2,2),2,3)/4
        kw=dict(out_hw={6:(8,8),5:(8,8),3:(16,16),2:(32,32),1:(64,64)}[i],
                padding={6:(3,0),5:(0,3),3:(2,2),2:(2,1),1:(1,2)}[i],
                stride=(2,2) if i in [1,2] else (1,1),
                dilation=(2,2) if i==3 else (1,1))
        if i==1 or mode=="inverse":
            D=inverse_kernel(D,K,**kw,ridge=ridge)
        else:
            if mode=="norm": K=K/(np.linalg.norm(K,axis=(1,2,3),keepdims=True)**2+1e-8)
            D=transpose_kernels(D,K,**kw)
    return D,histories
# Save source for later reusable algebraic decoding.
text='''\ndef decoder(W,mode="transpose",center=False,ridge=.5):
    F=W["fc2_w"]-W["fc2_w"].mean(0); C=np.maximum(F,0)@W["fc1_w"]
    yy,xx=np.mgrid[:8,:8]
    D=C[:,:,None,None]*np.exp(-((yy-3.5)**2+(xx-3.5)**2)/(2*.7**2))[None,None]
    histories={}
    for i in [6,5,4,3,2,1]:
        if center: D-=D.mean(0,keepdims=True)
        D=np.maximum(D,0); D/=np.sqrt((D*D).mean((1,2,3),keepdims=True))+1e-12
        histories[i]=D.copy(); K=W[f"conv{i}_w"]
        if i==4:
            if mode=="inverse":
                Kfull=np.zeros((96,96,3,3))
                for g in range(4): Kfull[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
                Kfull[np.arange(96),np.arange(96),1,1]+=1
                D=inverse_kernel(D,Kfull,(8,8),padding=(1,1),ridge=ridge)
            else: D=D+transpose_kernels(D,K,(8,8),padding=(1,1),groups=4)
            continue
        if i==3: D=np.repeat(np.repeat(D,2,2),2,3)/4
        kw=dict(out_hw={6:(8,8),5:(8,8),3:(16,16),2:(32,32),1:(64,64)}[i],
                padding={6:(3,0),5:(0,3),3:(2,2),2:(2,1),1:(1,2)}[i],
                stride=(2,2) if i in [1,2] else (1,1),
                dilation=(2,2) if i==3 else (1,1))
        if i==1 or mode=="inverse": D=inverse_kernel(D,K,**kw,ridge=ridge)
        else:
            if mode=="norm": K=K/(np.linalg.norm(K,axis=(1,2,3),keepdims=True)**2+1e-8)
            D=transpose_kernels(D,K,**kw)
    return D,histories
'''
open("/work/weight_templates.py","a").write(text)
out={}
for mode,center,ridge in [("transpose",True,.1),("norm",False,.1),("inverse",False,1.),("inverse",True,1.),("inverse",False,.1)]:
    label=f"{mode}_{center}_{ridge}"
    D,H=decoder(W,mode,center,ridge)
    out[label]=D
    np.savez(f"/work/template_{label}.npz",D=D,**{f"h{i}":v for i,v in H.items()})
    C=D.mean((2,3)); C-=C.mean(0)
    C/=np.sqrt((C*C).mean())
    print(label,"relative RGB\n",np.round(C,2))
np.savez("/work/template_variants.npz",**out)
D=out["inverse_False_1.0"]
chars=" .:-=+*#%@"
for u in range(12):
    T=gaussian_filter(D[u].mean(0),2)[::4,::4]
    T=(T-T.min())/(T.max()-T.min()+1e-12)
    print("UNIT",u)
    for row in T: print("".join(chars[min(9,int(x*10))]*2 for x in row))
