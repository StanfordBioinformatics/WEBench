# WHY: Analyze only EXECUTE-returned outputs and states; do not run or fit a network.
import numpy as np, json
D=json.load(open('/work/design.json'))
Q=np.load('/work/normalized.npz')
all_err=[]
for p in (1,2,3):
    R=np.load(f'/work/pass_{p}.npz')
    print("Pass",p,"keys",R.files)
    y, yh=R['source__outputs'],R['answer__outputs']
    hs,hg=R['source__state'],R['answer__state']
    err=np.abs(yh-y)
    print(" max:",err.max(),"RMS:",np.sqrt(np.mean(err**2)))
    print(" per-output:",err.max(axis=(0,1)))
    print(" per-sequence:",err.max(axis=(1,2)))
    print(" bad steps:",np.count_nonzero(np.max(err,axis=2)>1e-4))
    print(" prefix 256 / 4096:",err[:,:256].max(),err.max())
    print(" FSM state max difference:",
          np.max(np.abs(hg[:,:,np.arange(16)]-
                        hs[:,:,D['fsm']]/Q['scales'][D['fsm']])))
    print(" pulse max difference:",
          np.max(np.abs(hg[:,:,D['pulse']]-hs[:,:,41]/Q['scales'][41])))
    print(" counter difference range:",
          (hg[:,:,D['counter']]/D['counter_scale']-hs[:,:,46]).min(),
          (hg[:,:,D['counter']]/D['counter_scale']-hs[:,:,46]).max())
    print(" second pulse maximum:",np.max(hs[:,:,7]))
    all_err.append(err)
e=np.concatenate(all_err,axis=0)
print("ALL 24 sequences: maximum",e.max(),"RMS",np.sqrt(np.mean(e**2)))
np.savez('/work/validation_summary.npz',
         max_error=np.array(e.max()),per_output=e.max(axis=(0,1)),
         per_sequence=e.max(axis=(1,2)),rms=np.sqrt(np.mean(e**2)))
