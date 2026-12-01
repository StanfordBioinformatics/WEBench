# WHY: Form transposed weight products from output-channel basis directions.
# These calculations never evaluate the trunk on an image.
import numpy as np, time
A = {k: np.asarray(v, dtype=np.float32) for k,v in W.items()}
def adjoint(d, w, hw, stride=1, padding=(0,0), dilation=1, groups=1):
    n, co, ho, wo = d.shape
    ci = w.shape[1]*groups
    h, wid = hw
    ans = np.zeros((n,ci,h,wid), dtype=np.float32)
    og, ig = co//groups, ci//groups
    for ky in range(w.shape[2]):
        yy = np.arange(ho)*stride-padding[0]+ky*dilation
        oy = np.where((yy>=0)&(yy<h))[0]
        iy = yy[oy]
        for kx in range(w.shape[3]):
            xx = np.arange(wo)*stride-padding[1]+kx*dilation
            ox = np.where((xx>=0)&(xx<wid))[0]
            ix = xx[ox]
            if not len(oy) or not len(ox): continue
            for group in range(groups):
                os = slice(group*og,(group+1)*og)
                ins = slice(group*ig,(group+1)*ig)
                z = d[:,os][:,:,oy[:,None],ox[None,:]]
                out = np.einsum("oi,noyx->niyx", w[os,:,ky,kx], z, optimize=True)
                ans[:,ins,iy[:,None],ix[None,:]] += out
    return ans
def project(d, rectify):
    gate = lambda v: np.maximum(v,0) if rectify else v
    d = gate(adjoint(d,A["conv6_w"],(8,8),padding=(3,0)))
    d = gate(adjoint(d,A["conv5_w"],(8,8),padding=(0,3)))
    d = gate(d + adjoint(d,A["conv4_w"],(8,8),padding=(1,1),groups=4))
    d = np.repeat(np.repeat(d,2,axis=2),2,axis=3)*0.25
    d = gate(adjoint(d,A["conv3_w"],(16,16),padding=(2,2),dilation=2))
    d = gate(adjoint(d,A["conv2_w"],(32,32),stride=2,padding=(2,1)))
    return adjoint(d,A["conv1_w"],(64,64),stride=2,padding=(1,2))
q=A["attn_q"]
ids=np.argsort(q)[-7:][::-1]
print("Chosen channels, q, bias, weight norm:")
for i in ids:
    print(int(i),float(q[i]),float(A["conv6_b"][i]),float(np.linalg.norm(A["conv6_w"][i])))
d=np.zeros((8,128,8,8),np.float32)
d[0,:,3:5,3:5]=q[:,None,None]/4
for n,i in enumerate(ids,1): d[n,i,3:5,3:5]=.25
start=time.time()
signed=project(d,False)
positive=project(d,True)
np.savez("/work/weight_templates.npz",signed=signed,positive=positive,ids=ids)
print("Projection seconds:",time.time()-start)
chars=np.array(list(" .:-=+*#%@"))
for n in range(8):
    print("\nRECTIFIED ADJOINT", "q" if n==0 else int(ids[n-1]))
    p=positive[n].mean(axis=0).reshape(32,2,32,2).mean(axis=(1,3))
    lim=np.percentile(np.abs(p),98)
    idx=np.clip(((p/lim+1)*4.5).astype(int),0,9)
    print("\n".join("".join(chars[row]) for row in idx))
    rgb=positive[n].sum(axis=(1,2))
    print("RGB signed sums:",rgb, "RGB norms:",np.linalg.norm(positive[n].reshape(3,-1),axis=1))
