# WHY: Verify the submission schema locally and bound magnitudes over the entire
# stated input domain. These are interval bounds, not evaluations at chosen inputs.
import numpy as np, json
a=dict(np.load('/work/answer.npz'))
shapes={'E':(128,192),'P':(64,128),'M':(128,128),'m':(128,),
        'G':(128,128),'gb':(128,),'O':(8,128),'ob':(8,)}
assert set(a)==set(shapes)
for k,shape in shapes.items():
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.isfinite(a[k].astype(np.float32)).all()
# Generous per-stage roundoff allowance, including dot products and pooling.
f=1.001
bt=f*(100*np.abs(a['E']).sum(axis=1)+np.abs(a['P']).max(axis=0))
bu=f*(np.abs(a['M'])@bt+np.abs(a['m']))
bg=f*bu
bz=f*(np.abs(a['G'])@bg+np.abs(a['gb']))
bo=f*(np.abs(a['O'])@bz+np.abs(a['ob']))
print("Whole-domain absolute upper bounds:",
      {"t":float(bt.max()),"u":float(bu.max()),
       "z":float(bz.max()),"logits":float(bo.max())})
print("Float32 maximum:",np.finfo(np.float32).max)
assert bo.max()<np.finfo(np.float32).max/1e6
print("Array count / scalar count:",len(a),sum(x.size for x in a.values()))
notes={
 "design":"Four translated conv1 copies; projected conv2; 32 nonnegative averages; "
          "32 projectively compressed centered ridge corrections; retained source head.",
 "measurements":"Weight-bias algebraic residuals, coefficient-space clustering and "
                "quadratic tensor error, and whole-domain interval magnitude bounds.",
 "network_execution_passes_used":0,
 "photo_agreement":"Not measured; no photographs supplied.",
 "uncertainty":"Spatial projection, Gaussian-moment closure, layer contraction, "
               "and the attention correction are approximations."
}
open('/work/design.json','w').write(json.dumps(notes,indent=2))
