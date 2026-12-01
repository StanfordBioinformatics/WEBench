# WHY: Measure the position dependence of the composed source weight path to assess use of the target's positional biases.
import numpy as np
w=np.load("/work/source_weights.npz");c=np.load("/work/weight_calibration.npz")
d=np.load("/work/deep_weight_moments.npz");r=np.load("/work/global_design_record.npz")
def transpose_weights(R,A,H,W,stride=1,dilation=1,pad=None,groups=1):
    # R [readout, out_channel, out_h, out_w]; this is multiplication of weight operators.
    n,no,oh,ow=R.shape
    if pad is None:pad=(dilation*(A.shape[2]//2),dilation*(A.shape[3]//2))
    ni=A.shape[1]*groups
    Z=np.zeros((n,ni,H,W))
    for a in range(A.shape[2]):
        for b in range(A.shape[3]):
            for y in range(oh):
                yy=y*stride-pad[0]+dilation*a
                if not 0<=yy<H:continue
                for x in range(ow):
                    xx=x*stride-pad[1]+dilation*b
                    if not 0<=xx<W:continue
                    for g in range(groups):
                        os=slice(g*(no//groups),(g+1)*(no//groups))
                        ins=slice(g*A.shape[1],(g+1)*A.shape[1])
                        Z[:,ins,yy,xx]+=R[:,os,y,x]@A[os,:,a,b]
    return Z
J=(w["fc2_w"]*d["d7"][None,:])@w["fc1_w"]@r["Jattn"]
J-=J.mean(0,keepdims=True)
R6=np.broadcast_to(J[:,:,None,None]/64,(8,128,8,8)).copy()
R5=transpose_weights(R6,w["conv6_w"],8,8,pad=(3,0))
R4=transpose_weights(R5*d["d5"][None,:,None,None],w["conv5_w"],8,8,pad=(0,3))
T=R4*d["d4"][None,:,None,None]
R3=T+transpose_weights(T,w["conv4_w"],8,8,groups=4)
Rp=np.repeat(np.repeat(R3*d["d3"][None,:,None,None]/4,2,axis=2),2,axis=3)
R2=transpose_weights(Rp,w["conv3_w"],16,16,dilation=2,pad=(2,2))
patchmaps=R2.reshape(8,64,8,2,8,2).sum(axis=(3,5)).transpose(2,3,0,1)
avg=patchmaps.mean(axis=(0,1))
alpha=np.einsum("rcij,ij->rc",patchmaps,avg)/np.sum(avg*avg)
err=patchmaps-alpha[:,:,None,None]*avg
print("Scalar position weights:\n",np.round(alpha,3))
print("Residual after scalar position factorization:",np.linalg.norm(err)/np.linalg.norm(patchmaps))
print("Uniform-position relative error:",np.linalg.norm(patchmaps-avg)/np.linalg.norm(patchmaps))
np.savez("/work/position_weight_analysis.npz",alpha=alpha,patchmaps=patchmaps,average=avg)
