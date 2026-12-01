# WHY: Form spatial class templates by transposed weight products only, with no forward network evaluation.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def transpose_kernel(d,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    # Algebraic transpose of the convolution's linear operator.
    n,cout,ho,wo=d.shape
    ci,hi,wi=shape
    out=np.zeros((n,ci,hi,wi))
    co_g=cout//groups; ci_g=ci//groups
    for yy in range(k.shape[2]):
        y=np.arange(ho)*stride-pad[0]+yy*dilation
        iy=np.flatnonzero((y>=0)&(y<hi)); yyin=y[iy]
        for xx in range(k.shape[3]):
            x=np.arange(wo)*stride-pad[1]+xx*dilation
            ix=np.flatnonzero((x>=0)&(x<wi)); xxin=x[ix]
            if not len(iy) or not len(ix): continue
            for g in range(groups):
                z=d[:,g*co_g:(g+1)*co_g][:,:,iy][:,:,:,ix]
                z=np.einsum("nohw,oi->nihw",z,k[g*co_g:(g+1)*co_g,:,yy,xx],optimize=True)
                for a,b in enumerate(yyin):
                    out[:,g*ci_g:(g+1)*ci_g,b,xxin] += z[:,:,a,:].transpose(2,0,1)
    return out

# Save the algebraic helper for later weight analyses.
import inspect
# Source is written explicitly because sandbox source inspection need not be available.
src='''import numpy as np
def transpose_kernel(d,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,cout,ho,wo=d.shape
    ci,hi,wi=shape
    out=np.zeros((n,ci,hi,wi))
    co_g=cout//groups; ci_g=ci//groups
    for yy in range(k.shape[2]):
        y=np.arange(ho)*stride-pad[0]+yy*dilation
        iy=np.flatnonzero((y>=0)&(y<hi)); yyin=y[iy]
        for xx in range(k.shape[3]):
            x=np.arange(wo)*stride-pad[1]+xx*dilation
            ix=np.flatnonzero((x>=0)&(x<wi)); xxin=x[ix]
            if not len(iy) or not len(ix): continue
            for g in range(groups):
                z=d[:,g*co_g:(g+1)*co_g][:,:,iy][:,:,:,ix]
                z=np.einsum("nohw,oi->nihw",z,k[g*co_g:(g+1)*co_g,:,yy,xx],optimize=True)
                for a,b in enumerate(yyin):
                    out[:,g*ci_g:(g+1)*ci_g,b,xxin] += z[:,:,a,:].transpose(2,0,1)
    return out
'''
open("/work/weight_transpose.py","w").write(src)
F=w["fc2_w"].copy()
for group in ([0,1,3,7],[2,4,5,6]):
    F[group]-=F[group].mean(0)
allout={}
for norm in ("raw","unitnorm"):
    K={}
    for i in range(1,7):
        a=w[f"conv{i}_w"].copy()
        if norm=="unitnorm":
            a/=np.linalg.norm(a.reshape(len(a),-1),axis=1)[:,None,None,None]
        K[i]=a
    d=np.maximum(F@w["fc1_w"],0)
    d=np.broadcast_to(d[:,:,None,None],(8,128,8,8)).copy()
    d=np.maximum(transpose_kernel(d,K[6],(128,8,8),pad=(3,0)),0)
    d=np.maximum(transpose_kernel(d,K[5],(96,8,8),pad=(0,3)),0)
    d=np.maximum(d+transpose_kernel(d,K[4],(96,8,8),pad=(1,1),groups=4),0)
    d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
    d=np.maximum(transpose_kernel(d,K[3],(64,16,16),pad=(2,2),dilation=2),0)
    d=np.maximum(transpose_kernel(d,K[2],(32,32,32),stride=2,pad=(2,1)),0)
    a=d.sum((2,3))
    a/=a.sum(1,keepdims=True)
    allout[norm+"_filtermass"]=a
    print(norm,"filter masses\n",a)
    rgb=transpose_kernel(d,K[1],(3,64,64),stride=2,pad=(1,2))
    allout[norm+"_template"]=rgb
    print(norm,"RGB template means",rgb.mean((2,3)))
    print(norm,"RGB mass contrast",a@w["conv1_w"].sum((2,3)))
np.savez("/work/spatial_templates.npz",**allout)
