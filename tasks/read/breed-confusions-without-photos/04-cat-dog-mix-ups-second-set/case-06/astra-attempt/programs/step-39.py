# WHY: Form transposed-kernel products of weight-derived class directions to inspect spatial/color structure.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def transpose_dirs(D,K,H,Wout,stride=1,pad=(0,0),dilation=1,groups=1):
    # D contains directions in output-channel coordinates, not network activations.
    batch,cout,ho,wo=D.shape
    ci=K.shape[1]*groups
    Z=np.zeros((batch,ci,H,Wout))
    ocg=cout//groups;icg=ci//groups
    for g in range(groups):
        ds=D[:,g*ocg:(g+1)*ocg]
        ks=K[g*ocg:(g+1)*ocg]
        for a in range(K.shape[2]):
            iy=np.arange(ho)*stride-pad[0]+a*dilation
            oy=np.where((iy>=0)&(iy<H))[0]
            for b in range(K.shape[3]):
                ix=np.arange(wo)*stride-pad[1]+b*dilation
                ox=np.where((ix>=0)&(ix<Wout))[0]
                if len(oy)==0 or len(ox)==0:continue
                temp=np.einsum("bohw,oi->bihw",ds[:,:,oy[:,None],ox],ks[:,:,a,b],optimize=True)
                for k,yy in enumerate(iy[oy]):
                    Z[:,g*icg:(g+1)*icg,yy,ix[ox]]+=temp[:,:,k,:]
    return Z
A=np.asarray(W["fc2_w"]);A=A-A.mean(0)
Dhead=A@np.asarray(W["fc1_w"])
result={}
for support in ["uniform","central"]:
    D=np.zeros((8,128,8,8))
    if support=="uniform":D[:]=Dhead[:,:,None,None]/64
    else:D[:,:,3:5,3:5]=Dhead[:,:,None,None]/4
    def guide(Z):
        Z=Z-Z.mean(0,keepdims=True)
        return np.maximum(Z,0)/max(np.linalg.norm(Z),1e-12)
    D=transpose_dirs(guide(D),np.asarray(W["conv6_w"]),8,8,pad=(3,0))
    D=transpose_dirs(guide(D),np.asarray(W["conv5_w"]),8,8,pad=(0,3))
    D=guide(D)
    D=D+transpose_dirs(D,np.asarray(W["conv4_w"]),8,8,pad=(1,1),groups=4)
    D=np.repeat(np.repeat(guide(D),2,axis=2),2,axis=3)/4
    D=transpose_dirs(D,np.asarray(W["conv3_w"]),16,16,pad=(2,2),dilation=2)
    D=transpose_dirs(guide(D),np.asarray(W["conv2_w"]),32,32,stride=2,pad=(2,1))
    D=transpose_dirs(guide(D),np.asarray(W["conv1_w"]),64,64,stride=2,pad=(1,2))
    result[support]=D
    sm=gaussian_filter(D,(0,0,1.4,1.4))
    print(support,"spatial RGB sums:\n",sm.sum((2,3)))
    if support=="central":
        chars=np.array(list(" .:-=+*#%@"))
        for u in range(8):
            im=zoom(sm[u].mean(0),(20/64,20/64),order=1)
            lo,hi=np.quantile(im,[.02,.98])
            idx=np.clip(((im-lo)/(hi-lo+1e-12)*9).astype(int),0,9)
            print("UNIT",u)
            for row in idx: print("".join(chars[row]))
np.savez("/work/reverse_weight_directions.npz",**result)
