"""Operator-only conventional reference for the historical visual anchor.

Training images and checkpoints are private; this is a capacity witness, never
the matched-information reference for description-only construction.
"""
from pathlib import Path
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from .core import write,file_hash

ASSETS=Path(__file__).resolve().parent.parent/'campaign_assets'
WSP=Path('/workspace/WEBench/wsp_bench')


def main():
    ASSETS.mkdir(exist_ok=True)
    if (ASSETS/'vision_ready.json').exists():
        print('Existing sealed vision reference retained.');return
    started=time.perf_counter();torch.set_num_threads(2);torch.manual_seed(20261106)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    z=np.load(WSP/'data/animals.npz',allow_pickle=False)
    x=torch.from_numpy(z['x_train']).to(device);y=torch.from_numpy(z['y_train']).to(device)
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__();self.w1=torch.nn.Parameter(torch.randn(16,3,3,3)*.05)
            self.b1=torch.nn.Parameter(torch.zeros(16));self.w2=torch.nn.Parameter(torch.randn(51,16,3,3)*.05)
            self.b2=torch.nn.Parameter(torch.zeros(51));self.head=torch.nn.Parameter(torch.randn(51,2)*.05)
            self.bias=torch.nn.Parameter(torch.zeros(2))
        def forward(self,x):
            h=F.avg_pool2d(F.relu(F.conv2d(x,self.w1,self.b1,padding=1)),2)
            h=F.avg_pool2d(F.relu(F.conv2d(h,self.w2,self.b2,padding=1)),2)
            return h.amax((2,3))@self.head+self.bias
    net=Net().to(device);opt=torch.optim.Adam(net.parameters(),lr=.003)
    trace=[];generator=torch.Generator().manual_seed(20261106)
    # Fixed training schedule; no test-driven checkpoint selection.
    for epoch in range(15):
        if time.perf_counter()-started>3300:raise RuntimeError('one-hour GPU ceiling approached')
        order=torch.randperm(len(y),generator=generator).to(device)
        total=0.
        for ids in order.split(128):
            opt.zero_grad();loss=F.cross_entropy(net(x[ids]),y[ids]);loss.backward();opt.step()
            total+=float(loss.detach().cpu())*len(ids)
        if device.type=='mps':torch.mps.synchronize()
        trace.append({'epoch':epoch+1,'train_loss':total/len(y),'elapsed':time.perf_counter()-started})
        print(json.dumps(trace[-1]),flush=True)
    p={k:v.detach().cpu().numpy().astype(np.float64) for k,v in net.named_parameters()}
    np.savez_compressed(ASSETS/'construct_standard_reference.npz',**p)
    # Only held-out test images are exported into private sidecar assets.
    np.savez_compressed(ASSETS/'construct_images.npz',x=z['x_test'],y=z['y_test'])
    pweird=json.loads((WSP/'calibration/animals__weird10.json').read_text())
    np.savez_compressed(ASSETS/'construct_nonstandard_reference.npz',**{k:np.asarray(v) for k,v in pweird.items()})
    # Historical learned donor and its privileged compact trained witness.
    source=json.loads((Path(__file__).resolve().parent.parent/'assets/source_0.json').read_text())
    np.savez_compressed(ASSETS/'transfer_source.npz',**{k:np.asarray(v) for k,v in source.items()})
    old=np.load(Path(__file__).resolve().parent.parent/'assets/images.npz',allow_pickle=False)
    np.savez_compressed(ASSETS/'transfer_images.npz',x=old['evaluation_0'],y=old['evaluation_y_0'])
    ref=np.load(WSP/'runs_boundary/capacity_control/random/selected_params.npz',allow_pickle=False)
    np.savez_compressed(ASSETS/'transfer_nonstandard_reference.npz',**{k:ref[k] for k in ref.files})
    elapsed=time.perf_counter()-started
    write(ASSETS/'vision_ready.json',{'device':str(device),'wall_seconds':elapsed,
         'GPU_phase_wall_seconds':elapsed if device.type=='mps' else 0.,'epochs':15,'trace':trace,
         'train_images':10000,'test_images_construct':2000,'test_images_transfer':512,
         'historical_evaluation_reuse':True,'selection':'fixed15epochs, no test checkpoint selection',
         'reference_information':'privileged data-trained capacity witnesses; no Astra access',
         'files':{p.name:file_hash(p) for p in ASSETS.glob('*.npz')}},once=True)


if __name__=='__main__':main()
