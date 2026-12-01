# WHY: Summarize observed outputs and inspect weight-only reverse projections.
# Reverse projections below start from class-weight differences, never from inputs.
import numpy as np,json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=180)
bp=json.load(open("/work/batch_by_pass.json"))+list(range(8,16))
Z=np.full((800,8),np.nan)
for p,b in enumerate(bp,1):
    Z[b*16:(b+1)*16]=np.load(f"/work/pass_{p}.npz")["source__outputs"]
np.save("/work/measured_logits.npy",Z);json.dump(bp,open("/work/batch_by_pass.json","w"))
P=softmax(Z[:256].reshape(32,8,8),axis=-1)
L=Z[:256].reshape(32,8,8)
print("32-portrait mean probabilities:\n",P.mean(0))
pairs=np.array([2,7,0,6,5,4,3,1])
for j in range(8):
    d=L[:,j,pairs[j]]-L[:,j,j]
    print(j,"other-own",round(float(d.mean()),3),"by framing",
          [round(float(d[t::4].mean()),3) for t in range(4)])
print("Paired contrasts, positive means exchanged units:")
for j,k in [(0,2),(1,7),(3,6),(4,5)]:
    d=(L[:,j,k]-L[:,j,j])+(L[:,k,j]-L[:,k,k])
    print((j,k),round(float(d.mean()),3),"by framing",
          [round(float(d[t::4].mean()),3) for t in range(4)])

def reverse_product(D,K,stride=1,dilation=1):
    b,o,h,w=D.shape
    oo,ii,kh,kw=K.shape
    R=np.zeros((b,ii,(h-1)*stride+(kh-1)*dilation+1,
                       (w-1)*stride+(kw-1)*dilation+1))
    for y in range(kh):
        for x in range(kw):
            part=np.einsum("bohw,oi->bihw",D,K[:,:,y,x],optimize=True)
            R[:,:,y*dilation:y*dilation+h*stride:stride,
                  x*dilation:x*dilation+w*stride:stride]+=part
    return R
D=(W["fc2_w"]-W["fc2_w"][pairs])@W["fc1_w"]
D=D[:,:,None,None]
R4=np.zeros((96,96,3,3))
for g in range(4):
    R4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
levels={}
for layer in [6,5,4,3,2,1]:
    D=np.maximum(D,0)
    D/=np.maximum(np.sqrt(np.mean(D*D,axis=(1,2,3),keepdims=True)),1e-12)
    if layer==3:D=np.repeat(np.repeat(D,2,2),2,3)/4
    K=R4 if layer==4 else W[f"conv{layer}_w"]
    D=reverse_product(D,K,stride=2 if layer in [1,2] else 1,dilation=2 if layer==3 else 1)
    levels[layer]=D
np.save("/work/reverse_weight_templates.npy",D)
print("Reverse weight templates",D.shape)
for j in range(8):
    T=D[j]
    mean=T.mean((1,2));std=T.std()
    gy=np.mean(np.diff(T,axis=1)**2)**.5/std
    gx=np.mean(np.diff(T,axis=2)**2)**.5/std
    print(j,"RGB sums normalized",np.round(mean/std,3),"relative y/x variation",round(gy,3),round(gx,3))
chars=np.array(list(" .:-=+*#%@"))
for j in [1,7,3,6]:
    t=D[j].mean(0)[15:79,14:78].reshape(32,2,32,2).mean((1,3))
    lo,hi=np.percentile(t,[3,97])
    t=np.clip((t-lo)/(hi-lo),0,.9999)
    print("\nWeight-only contrast template",j)
    print("\n".join("".join(chars[(r*10).astype(int)]) for r in t))
