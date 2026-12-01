# WHY: Form algebraic products of weight matrices and summarize first-layer filters.
# These are weight-path descriptors, not network activations or outputs.
import numpy as np
W=dict(np.load("/work/weights_copy.npz"))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K={i:W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
K[4]=K4+np.eye(96)
F=W["fc2_w"]-W["fc2_w"].mean(0)
print("head through fc1 cosine:")
A=F@W["fc1_w"]
def cos(A):
    return A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
print(cos(A))
desc={}
for mode in ['signed','positive','centered','halfpositive','normed']:
    def transform(M):
        if mode=='positive': return np.maximum(M,0)
        if mode=='centered': return M-M.mean(0,keepdims=True)
        if mode=='halfpositive': return M+0.5*np.abs(M)
        if mode=='normed': return M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-8)
        return M
    A=F@transform(W['fc1_w'])
    for i in [6,5,4,3,2]:
        A=A@transform(K[i])
    A=A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
    desc[mode]=A
    colors=A@K[1]
    print(mode,"RGB sum / luminance / red-blue:")
    print(np.c_[colors,colors.sum(1),colors[:,0]-colors[:,2]])
    print("top conv1 channels:",np.argsort(A,axis=1)[:,-5:][:,::-1])
c=W["conv1_w"]
dc=c.sum((2,3))
low=np.linalg.norm(dc,axis=1)
high=np.sqrt((c*c).sum((1,2,3))-((dc*dc).sum(1)/15))
print("conv1: channel, bias, RGB DC, highpass norm")
print(np.c_[np.arange(32),W["conv1_b"],dc,high])
np.savez("/work/descriptors1.npz",**desc,**{f"K{i}":K[i] for i in range(1,7)})
