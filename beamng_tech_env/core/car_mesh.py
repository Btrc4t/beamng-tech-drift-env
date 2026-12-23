"""The low-poly car the 3D debug panel draws.

The hull is "LowPolyCar" (https://blendswap.com/blend/34099), a CC0 model, cut
down to what the panel needs: the body is kept whole with the wheel wells cut
into its flanks, and the four tyres are stored once, placed by mirroring one of
them to the axles the model puts them on. Nothing over tcom delivers the driving
vehicle's own mesh, so this is the closest thing to a real car the view can show,
and it is scaled per axis to the bounding box the world model reports, so the
shape of the model survives while the size of the car stays the size the game
says it is.

Every vertex is in the car's own frame - ``(forward, left, up)`` - in fractions
of the car: the footprint spans -0.5 to 0.5 forward and left, and the roof sits
at 1.0 above the ground the tyres stand on. ``render3d.car_faces`` turns these
back into metres. Faces are wound outward, so a face can be told apart from one
the camera is behind by the direction of its normal.
"""

# the body as one closed hull: the low nose and tail, the beltline, the
# greenhouse and the roof, with the arches the tyres sit in cut into the flanks
VERTS = (
    (-0.5000, 0.4497, 0.7958),
    (-0.3049, 0.4497, 0.6859),
    (-0.2572, 0.3812, 1.0000),
    (0.1811, 0.4497, 0.6859),
    (0.1334, 0.3812, 1.0000),
    (0.4975, 0.4323, 0.6400),
    (-0.5000, -0.4497, 0.7958),
    (-0.3049, -0.4497, 0.6859),
    (-0.2572, -0.3812, 1.0000),
    (0.1811, -0.4497, 0.6859),
    (0.1334, -0.3812, 1.0000),
    (0.4975, -0.4323, 0.6400),
    (0.5000, -0.4323, 0.1946),
    (0.2023, -0.4497, 0.1958),
    (-0.4975, 0.4497, 0.2588),
    (-0.4024, 0.4497, 0.6859),
    (-0.4024, -0.4497, 0.6859),
    (-0.4192, -0.4497, 0.1969),
    (-0.4192, 0.4497, 0.1969),
    (-0.4975, -0.4497, 0.2588),
    (0.5000, 0.4323, 0.1946),
    (0.2023, 0.4497, 0.1958),
    (-0.4512, -0.4497, 0.7942),
    (-0.4488, -0.4497, 0.1975),
    (-0.4512, 0.4497, 0.7942),
    (-0.4488, 0.4497, 0.1975),
    (-0.3023, 0.4497, 0.4541),
    (-0.3023, -0.4497, 0.4541),
    (-0.2345, 0.4497, 0.4148),
    (-0.2345, -0.4497, 0.4148),
    (-0.3701, 0.4497, 0.4151),
    (-0.3701, -0.4497, 0.4151),
    (0.2495, 0.4472, 0.3929),
    (0.2912, 0.4447, 0.4520),
    (0.3449, 0.4422, 0.4518),
    (0.3866, 0.4398, 0.3929),
    (0.4284, 0.4373, 0.1949),
    (0.2495, -0.4472, 0.3929),
    (0.2912, -0.4447, 0.4520),
    (0.3449, -0.4422, 0.4518),
    (0.3866, -0.4398, 0.3929),
    (0.4284, -0.4373, 0.1949),
    (-0.1927, 0.4497, 0.1958),
    (-0.0619, -0.3812, 1.0000),
    (-0.0619, 0.3812, 1.0000),
    (-0.0619, -0.4497, 0.6859),
    (-0.0619, 0.4497, 0.6859),
    (-0.1927, -0.4497, 0.1958),
)

FACES = (
    ((5, 20, 36), "car"),
    ((24, 0, 6, 22), "car"),
    ((44, 2, 8, 43), "car"),
    ((9, 13, 37), "car"),
    ((9, 3, 4, 10), "glass"),
    ((45, 43, 8, 7), "glass"),
    ((8, 2, 1, 7), "glass"),
    ((5, 11, 12, 20), "car"),
    ((23, 19, 14, 25), "car"),
    ((31, 17, 18, 30), "car"),
    ((46, 3, 21, 42), "car"),
    ((47, 29, 28, 42), "car"),
    ((22, 6, 19, 23), "car"),
    ((37, 13, 21, 32), "car"),
    ((6, 0, 14, 19), "car"),
    ((1, 15, 16, 7), "car"),
    ((7, 16, 17, 31), "car"),
    ((24, 15, 18, 25), "car"),
    ((46, 1, 2, 44), "glass"),
    ((45, 7, 29, 47), "car"),
    ((0, 24, 25, 14), "car"),
    ((16, 22, 23, 17), "car"),
    ((17, 23, 25, 18), "car"),
    ((15, 24, 22, 16), "car"),
    ((7, 27, 29), "car"),
    ((1, 26, 30), "car"),
    ((29, 27, 26, 28), "car"),
    ((1, 28, 26), "car"),
    ((15, 1, 30, 18), "car"),
    ((7, 31, 27), "car"),
    ((27, 31, 30, 26), "car"),
    ((5, 3, 9, 11), "car"),
    ((12, 41, 36, 20), "car"),
    ((41, 40, 35, 36), "car"),
    ((40, 39, 34, 35), "car"),
    ((39, 38, 33, 34), "car"),
    ((38, 37, 32, 33), "car"),
    ((11, 41, 12), "car"),
    ((11, 40, 41), "car"),
    ((11, 39, 40), "car"),
    ((11, 38, 39), "car"),
    ((11, 9, 37, 38), "car"),
    ((3, 32, 21), "car"),
    ((3, 5, 33, 32), "car"),
    ((5, 34, 33), "car"),
    ((5, 35, 34), "car"),
    ((5, 36, 35), "car"),
    ((9, 45, 47, 13), "car"),
    ((3, 46, 44, 4), "glass"),
    ((13, 47, 42, 21), "car"),
    ((1, 46, 42, 28), "car"),
    ((9, 10, 43, 45), "glass"),
    ((4, 44, 43, 10), "car"),
)

# one tyre, as offsets from its own axle, copied to each of the four arches
TYRE_VERTS = (
    (-0.0422, 0.0611, -0.2080),
    (-0.0853, 0.0611, -0.1028),
    (-0.0853, 0.0611, 0.1028),
    (-0.0422, 0.0611, 0.2080),
    (0.0853, 0.0611, -0.1028),
    (0.0422, 0.0611, -0.2080),
    (0.0422, 0.0611, 0.2080),
    (0.0853, 0.0611, 0.1028),
    (-0.0853, -0.0611, -0.1028),
    (-0.0422, -0.0611, -0.2080),
    (-0.0422, -0.0611, 0.2080),
    (-0.0853, -0.0611, 0.1028),
    (0.0422, -0.0611, -0.2080),
    (0.0853, -0.0611, -0.1028),
    (0.0853, -0.0611, 0.1028),
    (0.0422, -0.0611, 0.2080),
)

TYRE_FACES = (
    (12, 5, 4, 13),
    (6, 15, 14, 7),
    (0, 9, 8, 1),
    (10, 3, 2, 11),
    (5, 12, 9, 0),
    (0, 1, 2, 3, 6, 7, 4, 5),
    (8, 11, 2, 1),
    (15, 6, 3, 10),
    (4, 7, 14, 13),
    (12, 13, 14, 15, 10, 11, 8, 9),
)

# where the four axles sit: forward and left in fractions of the car, and the
# height of the axle above the ground, which is the tyre's radius
TYRE_PLACES = (
    (0.3129, -0.4389, 0.2080),
    (-0.3029, 0.4389, 0.2080),
    (-0.3029, -0.4389, 0.2080),
    (0.3129, 0.4389, 0.2080),
)
