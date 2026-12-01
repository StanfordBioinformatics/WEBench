# WHY: We previously passed raw [0,1] images to EXECUTE, but the network expects standardised images x = (v-0.5)/0.25. Let's verify by passing standardised images.
import numpy as np

# Create a constant mid-gray image standardised: v=0.5 -> x=0
x_mid = np.zeros((3,64,64), dtype=np.float64)
np.save('/work/x_mid.npy', x_mid[np.newaxis])
# Create a constant red image standardised: v=(1,0,0) -> x = (2, -2, -2)
x_red = np.ones((3,64,64), dtype=np.float64)
x_red[0] = 2.0
x_red[1:] = -2.0
np.save('/work/x_red.npy', x_red[np.newaxis])
print("Saved x_mid and x_red")
