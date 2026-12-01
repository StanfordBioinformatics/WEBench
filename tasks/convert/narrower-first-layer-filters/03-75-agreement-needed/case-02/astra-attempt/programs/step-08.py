# WHY: Compare already constructed candidates using weight-only metrics, then write and audit the selected first-layer tensors.
import numpy as np
from pathlib import Path
z=np.load("/work/source_weights.npz")
q=np.load("/work/composite_quadratics.npz")
geo=np.load("/work/projection_geometry.npz")
B,it,ws=q["B"],q["it"],q["ws"]
coords,ix,pad=geo["coords"],geo["ix"],geo["pad"]
source=z["conv1_w"].reshape(32,45)
dc=z["conv1_w"].sum((2,3))
crop=z["conv1_w"][:,:,:,1:4].copy()
fold=crop.copy()
fold[:,:,:,0]+=z["conv1_w"][:,:,:,0]
fold[:,:,:,2]+=z["conv1_w"][:,:,:,4]
candidates={"crop":crop,"fold":fold}
for name in ["base_projection","downstream_projection","composite_diagonal","composite_coupled"]:
    candidates[name]=np.load("/work/"+name+".npz")["conv1_w"]
print("Weight-only composite objectives:")
for name,w in candidates.items():
    wm=np.einsum("ocij,cm->omij",w,B).reshape(-1)
    e=-ws.copy(); e[it]+=wm
    print(name, "regularized",float(e@q["Qreg"]@e),
          "full",float(e@q["Q"]@e),
          "DC error",float(np.max(np.abs(w.sum((2,3))-dc))))
n=256; f=2*np.pi*np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij"); r2=fx*fx+fy*fy
dif=coords[:,None,:]-coords[None,:,:]
L=np.ones((3,3))/3
importance=(z["conv2_w"]**2).sum((0,2,3))
print("\nRobustness of quadratic weight discrepancies across analytic priors:")
for alpha,blur in [(2.,.3),(2.,.5),(2.,.7),(2.5,.4)]:
    cs=[]
    for exponent in [alpha,alpha+.5]:
        spec=(r2+(2*np.pi/64)**2)**(-exponent/2)*np.exp(-blur**2*r2)
        ac=np.fft.ifft2(spec).real; ac/=ac[0,0]
        cs.append(ac[dif[:,:,0]%n,dif[:,:,1]%n]*pad)
    C=np.kron(2.8*L,cs[0])+np.kron(.1*(np.eye(3)-L),cs[1])
    A=C[np.ix_(ix,ix)]; T=C[np.ix_(ix,np.arange(45))]
    es=np.einsum("oi,ij,oj->o",source,C,source)
    print("prior",alpha,blur)
    for name,w in candidates.items():
        p=w.reshape(32,27)
        ep=np.einsum("oi,ij,oj->o",p,A,p)
        cross=np.einsum("oi,ij,oj->o",p,T,source)
        err=es+ep-2*cross
        print(" ",name,"weighted relative discrepancy",
              round(float(np.dot(importance,err)/np.dot(importance,es)),5),
              "mean normalized kernel correlation",
              round(float(np.mean(cross/np.sqrt(es*ep))),5))
chosen=candidates["composite_coupled"]
answer_w=np.asarray(chosen,dtype=np.float64)
answer_b=np.asarray(z["conv1_b"],dtype=np.float64).copy()
np.savez("/work/answer.npz",conv1_w=answer_w,conv1_b=answer_b)
with np.load("/work/answer.npz") as ans:
    assert set(ans.files)=={"conv1_w","conv1_b"}
    assert ans["conv1_w"].shape==(32,3,3,3)
    assert ans["conv1_b"].shape==(32,)
    for k in ans.files:
        assert ans[k].dtype==np.float64
        assert np.all(np.isfinite(ans[k]))
        assert np.max(np.abs(ans[k]))<=1e6
    assert np.array_equal(ans["conv1_b"],z["conv1_b"])
    runtime_w=ans["conv1_w"].astype(np.float32).astype(np.float64)
    print("\nFinal maximum weight:",float(np.max(np.abs(ans["conv1_w"]))))
    print("Float32-rounding DC discrepancy:",float(np.max(np.abs(runtime_w.sum((2,3))-dc))))
print("Wrote",Path("/work/answer.npz").stat().st_size,"bytes to /work/answer.npz")
print("No images, activations, logits, or EXECUTE results were used.")
