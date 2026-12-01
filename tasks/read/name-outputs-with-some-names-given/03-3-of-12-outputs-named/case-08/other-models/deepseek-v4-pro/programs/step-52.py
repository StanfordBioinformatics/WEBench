# WHY: Create a set of 16 diagnostic inputs varying shape, color, spots, size, white markings, and texture to probe unit responses.
import numpy as np

def draw_shape(img, shape='ellipse', yx_radii=None, color=None, position=None):
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    if shape == 'ellipse':
        cy, cx, ry, rx = position
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
    elif shape == 'rect':
        y0, y1, x0, x1 = position
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
    elif shape == 'circle':
        cy, cx, r = position
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
    for ch in range(3):
        img[ch, mask] = color[ch]
    return mask

# Colors in standardized space
blue_gray = np.array([-0.4, -0.2, 0.1])
silver = np.array([0.6, 0.6, 0.7])
cream = np.array([1.0, 0.6, 0.1])
brown = np.array([-0.4, -1.0, -1.4])
white = np.array([2.0, 2.0, 2.0])
black = np.array([-2.0, -2.0, -2.0])
red_tan = np.array([0.8, -0.4, -1.2])
wheat = np.array([0.9, 0.3, -0.4])
liver = np.array([-0.1, -0.8, -1.4])
golden = np.array([0.6, -0.2, -1.4])
orange = np.array([1.0, -0.5, -1.5])

inputs = []
# 0: round blue-gray body, small ears (British-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,18,16), color=blue_gray)  # round body
draw_shape(img, 'circle', position=(18,32,11), color=blue_gray)     # round head
draw_shape(img, 'circle', position=(10,22,4), color=blue_gray)      # small ears
draw_shape(img, 'circle', position=(10,42,4), color=blue_gray)
inputs.append(img)

# 1: sleek blue-gray body, large ears (Russian Blue-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,22,12), color=blue_gray)  # sleek body
draw_shape(img, 'circle', position=(18,32,9), color=blue_gray)
draw_shape(img, 'circle', position=(10,22,6), color=blue_gray)      # large ears
draw_shape(img, 'circle', position=(10,42,6), color=blue_gray)
inputs.append(img)

# 2: silver body with black spots (Egyptian Mau-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,20,13), color=silver)
draw_shape(img, 'circle', position=(18,32,9), color=silver)
draw_shape(img, 'circle', position=(10,22,5), color=silver)
draw_shape(img, 'circle', position=(10,42,5), color=silver)
# spots
yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
np.random.seed(0)
for _ in range(50):
    r = np.random.randint(25,50)
    c = np.random.randint(12,52)
    spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
    img[:, spot] = black[:, None]
inputs.append(img)

# 3: red-tan body with white chest, medium size, erect ears (Shiba-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,16,14), color=red_tan)
draw_shape(img, 'circle', position=(20,32,9), color=red_tan)
draw_shape(img, 'circle', position=(12,22,5), color=red_tan)  # erect ears
draw_shape(img, 'circle', position=(12,42,5), color=red_tan)
draw_shape(img, 'rect', position=(30,50,24,40), color=white)  # white chest
draw_shape(img, 'circle', position=(18,32,4), color=white)    # white blaze
inputs.append(img)

# 4: orange body, small, fluffy (Pomeranian-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(42,32,12,10), color=orange)  # small body
draw_shape(img, 'circle', position=(24,32,7), color=orange)
draw_shape(img, 'circle', position=(16,22,4), color=orange)
draw_shape(img, 'circle', position=(16,42,4), color=orange)
# fluffy texture
noise = np.random.randn(3,64,64).astype(np.float32) * 0.3
img += noise * 0.5
inputs.append(img)

# 5: wheat body, medium, folded ears, shaggy (Wheaten-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,17,14), color=wheat)
draw_shape(img, 'circle', position=(20,32,9), color=wheat)
# folded ears (hanging ellipses)
draw_shape(img, 'ellipse', position=(14,18,8,5), color=wheat)
draw_shape(img, 'ellipse', position=(14,46,8,5), color=wheat)
# shaggy texture
noise = np.random.randn(3,64,64).astype(np.float32) * 0.4
img += noise * 0.4
inputs.append(img)

# 6: liver body with white chest, larger, floppy ears (GSP-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(36,32,20,16), color=liver)
draw_shape(img, 'circle', position=(16,32,10), color=liver)
draw_shape(img, 'ellipse', position=(8,22,6,5), color=liver)  # floppy ears
draw_shape(img, 'ellipse', position=(8,42,6,5), color=liver)
draw_shape(img, 'rect', position=(30,50,24,40), color=white)  # white chest
draw_shape(img, 'rect', position=(8,18,29,35), color=white)   # white blaze
inputs.append(img)

# 7: golden body with black mask, large (Leonberger-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(36,32,24,18), color=golden)  # large body
draw_shape(img, 'circle', position=(14,32,12), color=golden)
draw_shape(img, 'circle', position=(6,22,7), color=golden)
draw_shape(img, 'circle', position=(6,42,7), color=golden)
draw_shape(img, 'circle', position=(10,32,7), color=black)  # black mask
inputs.append(img)

# 8: red body with white chest, muscular, broad head (Staffie-like)
img = np.zeros((3,64,64), dtype=np.float32)
red = np.array([1.0, -1.0, -1.5])
draw_shape(img, 'ellipse', position=(36,32,18,16), color=red)
draw_shape(img, 'circle', position=(16,32,10), color=red)
draw_shape(img, 'circle', position=(8,22,5), color=red)
draw_shape(img, 'circle', position=(8,42,5), color=red)
draw_shape(img, 'rect', position=(30,48,24,40), color=white)  # white chest
draw_shape(img, 'ellipse', position=(20,32,4,5), color=red*0.9)  # snout
inputs.append(img)

# 9: cream body with brown ears, no white (Siamese-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,18,14), color=cream)
draw_shape(img, 'circle', position=(18,32,10), color=brown)  # dark face
draw_shape(img, 'circle', position=(10,22,5), color=brown)
draw_shape(img, 'circle', position=(10,42,5), color=brown)
inputs.append(img)

# 10: cream body with brown points, white paws (Birman-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,18,14), color=cream)
draw_shape(img, 'circle', position=(18,32,10), color=brown)
draw_shape(img, 'circle', position=(10,22,5), color=brown)
draw_shape(img, 'circle', position=(10,42,5), color=brown)
draw_shape(img, 'rect', position=(52,62,22,30), color=white)  # white paws
draw_shape(img, 'rect', position=(52,62,34,42), color=white)
draw_shape(img, 'circle', position=(22,32,3), color=white)    # white chin
inputs.append(img)

# 11: cream body with brown points, white paws + larger white chin (Ragdoll-like)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,18,14), color=cream)
draw_shape(img, 'circle', position=(18,32,10), color=brown*0.8)
draw_shape(img, 'circle', position=(10,22,5), color=brown*0.8)
draw_shape(img, 'circle', position=(10,42,5), color=brown*0.8)
draw_shape(img, 'rect', position=(52,62,22,30), color=white)
draw_shape(img, 'rect', position=(52,62,34,42), color=white)
draw_shape(img, 'circle', position=(22,32,4), color=white)  # larger white chin
inputs.append(img)

# 12: round blue-gray body with white chest? No, but let's make a variant: solid blue-gray, round, no spots (British)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,18,16), color=blue_gray)
draw_shape(img, 'circle', position=(18,32,11), color=blue_gray)
draw_shape(img, 'circle', position=(10,22,4), color=blue_gray)
draw_shape(img, 'circle', position=(10,42,4), color=blue_gray)
# slightly different shade
inputs.append(img)

# 13: sleek silver body, no spots (just silver, to contrast with spotted)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,22,12), color=silver)
draw_shape(img, 'circle', position=(18,32,9), color=silver)
draw_shape(img, 'circle', position=(10,22,6), color=silver)
draw_shape(img, 'circle', position=(10,42,6), color=silver)
inputs.append(img)

# 14: red-tan body without white chest (to test white chest preference)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,16,14), color=red_tan)
draw_shape(img, 'circle', position=(20,32,9), color=red_tan)
draw_shape(img, 'circle', position=(12,22,5), color=red_tan)
draw_shape(img, 'circle', position=(12,42,5), color=red_tan)
# no white chest
inputs.append(img)

# 15: wheat body, medium, erect ears (to test ear shape)
img = np.zeros((3,64,64), dtype=np.float32)
draw_shape(img, 'ellipse', position=(38,32,17,14), color=wheat)
draw_shape(img, 'circle', position=(20,32,9), color=wheat)
draw_shape(img, 'circle', position=(12,22,5), color=wheat)  # erect ears
draw_shape(img, 'circle', position=(12,42,5), color=wheat)
inputs.append(img)

# Stack and flatten
inputs = np.stack(inputs, axis=0).reshape(16, -1)
np.save('/work/probe_v3.npy', inputs)
print("Saved probe_v3.npy")
