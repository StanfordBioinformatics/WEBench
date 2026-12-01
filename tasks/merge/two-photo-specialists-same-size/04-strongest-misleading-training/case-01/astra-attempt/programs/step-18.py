# WHY: Compare saved EXECUTE results for the prebuilt candidates; do not compute network activations or fit parameters.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz");m=np.load("/work/pass_2.npz");c=np.load("/work/pass_3.npz")
sets=np.load("/work/design_sets.npz")
def centered(x):return x-x.mean(axis=1,keepdims=True)
for p,off in [("A",0),("B",8)]:
    target=centered(r[p+"__outputs"])
    merged=centered(m["answer__outputs"][:,off:off+8])
    ctrl=centered(c["control_"+p+"__outputs"][:,off:off+8])
    print("\n",p,"source centered-logit RMS",np.sqrt(np.mean(target**2)))
    for name,z in [("phase control",ctrl),("merge",merged)]:
        print(name,"per-image centered error RMS",np.sqrt(np.mean((z-target)**2,axis=1)))
        print(name,"per-image argmax",z.argmax(1),"source argmax",target.argmax(1))
    print("merge versus control per-image RMS",np.sqrt(np.mean((merged-ctrl)**2,axis=1)))
    for layer,suf in [("conv6","6"),("fc1","1")]:
        x=r[p+"__"+layer]
        L=sets[p+"_L"+suf];D=sets[p+"_D"+suf]
        z=x[:,L].reshape(8,-1)
        print(layer,"declared-affine positive fractions by image",np.mean(z>0,axis=1))
        z=x[:,D].reshape(8,-1)
        print(layer,"declared-inactive max by image",z.max(1) if len(D) else "none")
