# WHY: Save the probe inputs with the required .npy path and run the probe candidate via EXECUTE to validate the input-space and conv1/attention conventions (one pass, 1 input x 1 network).
import numpy as np
x = np.load('/work/probe_in.npy')
np.save('/work/probe_inputs.npy', x.reshape(1,-1))
print('saved', x.shape)
