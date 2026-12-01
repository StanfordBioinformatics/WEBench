# WHY: Create a diverse set of 16 synthetic probe inputs to characterize unit responses.
import numpy as np

def make_inputs():
    inputs = np.zeros((16, 3, 64, 64), dtype=np.float32)
    # 0: solid mid-gray (0)
    inputs[0] = 0.0
    # 1: solid red (+1 on R, -1 on G,B)
    inputs[1,0] = 1.0; inputs[1,1] = -1.0; inputs[1,2] = -1.0
    # 2: solid green (-1 on R, +1 on G, -1 on B)
    inputs[2,0] = -1.0; inputs[2,1] = 1.0; inputs[2,2] = -1.0
    # 3: solid blue (-1,-1,1)
    inputs[3,0] = -1.0; inputs[3,1] = -1.0; inputs[3,2] = 1.0
    # 4: solid white (+2 all)
    inputs[4] = 2.0
    # 5: solid black (-2 all)
    inputs[5] = -2.0
    # 6: spotted pattern: 4x4 blocks of +2 and -2 alternating
    for i in range(64):
        for j in range(64):
            if (i//16 + j//16) % 2 == 0:
                inputs[6,:,i,j] = 2.0
            else:
                inputs[6,:,i,j] = -2.0
    # 7: vertical stripes: 8-pixel wide alternating +2/-2
    for j in range(64):
        if (j // 8) % 2 == 0:
            inputs[7,:,:,j] = 2.0
        else:
            inputs[7,:,:,j] = -2.0
    # 8: horizontal stripes: 8-pixel tall
    for i in range(64):
        if (i // 8) % 2 == 0:
            inputs[8,:,i,:] = 2.0
        else:
            inputs[8,:,i,:] = -2.0
    # 9: center bright patch: 16x16 square of +2 on 0 background
    inputs[9] = 0.0
    inputs[9,:, 24:40, 24:40] = 2.0
    # 10: center dark patch: -2 on 0
    inputs[10] = 0.0
    inputs[10,:, 24:40, 24:40] = -2.0
    # 11: top bright, bottom dark gradient (vertical ramp)
    ramp = np.linspace(2, -2, 64)
    for ch in range(3):
        inputs[11,ch] = np.tile(ramp[:, None], (1,64))
    # 12: left bright, right dark gradient (horizontal ramp)
    ramp = np.linspace(2, -2, 64)
    for ch in range(3):
        inputs[12,ch] = np.tile(ramp[None, :], (64,1))
    # 13: high-frequency noise: uniform random in [-2,2]
    np.random.seed(42)
    inputs[13] = np.random.uniform(-2, 2, (3,64,64)).astype(np.float32)
    # 14: low-frequency: smooth random by blurring
    from scipy.ndimage import gaussian_filter
    rand = np.random.uniform(-2, 2, (3,16,16))
    up = np.zeros((3,64,64))
    for ch in range(3):
        up[ch] = rand[ch].repeat(4, axis=0).repeat(4, axis=1)
    inputs[14] = gaussian_filter(up, sigma=2.0)
    # 15: "cat face" simple: oval with two dark ears and dark center (nose)
    # We'll create a simple pattern: a central ellipse bright, with two dark spots at top, dark spot center.
    xx, yy = np.meshgrid(np.arange(64), np.arange(64))
    cx, cy = 32, 32
    # body ellipse
    body = ((xx-cx)/20)**2 + ((yy-cy)/25)**2 < 1
    # ears: two circles at top
    ear1 = ((xx-(cx-10))/8)**2 + ((yy-(cy-20))/8)**2 < 1
    ear2 = ((xx-(cx+10))/8)**2 + ((yy-(cy-20))/8)**2 < 1
    # eyes
    eye1 = ((xx-(cx-6))/5)**2 + ((yy-(cy-5))/5)**2 < 1
    eye2 = ((xx-(cx+6))/5)**2 + ((yy-(cy-5))/5)**2 < 1
    # nose
    nose = ((xx-cx)/4)**2 + ((yy-(cy+8))/4)**2 < 1
    img = np.zeros((3,64,64), dtype=np.float32)
    img[:, body] = 1.0  # bright body
    img[:, ear1] = -1.0  # dark ears
    img[:, ear2] = -1.0
    img[:, eye1] = -1.5  # dark eyes
    img[:, eye2] = -1.5
    img[:, nose] = -1.0
    inputs[15] = img
    return inputs.reshape(16, -1)

inputs = make_inputs()
np.save('/work/probe_inputs.npy', inputs)
print("Saved 16 probe inputs to /work/probe_inputs.npy")
