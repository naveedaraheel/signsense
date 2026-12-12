"""Which MediaPipe landmarks we keep. The web app (web/src/core) must use the same lists.

Per frame: 2 hands x 21 points, 7 body points, 25 face points, each with x, y, z.
That is (42 + 7 + 25) * 3 = 222 numbers (PRD 10.2 asks for about 150 to 260).
"""

# MediaPipe pose indices: nose, shoulders, elbows, wrists.
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]

# MediaPipe face-mesh indices (478-point model).
FACE_BROWS = [70, 63, 105, 66, 107, 336, 296, 334, 293, 300]
FACE_EYES = [33, 133, 159, 145, 362, 263, 386, 374]  # corners and upper/lower lids
FACE_MOUTH = [61, 291, 0, 17, 13, 14]  # corners, outer top/bottom, inner top/bottom
FACE_NOSE = [1]
FACE_IDX = FACE_BROWS + FACE_EYES + FACE_MOUTH + FACE_NOSE

N_HANDS, N_HAND_PTS = 2, 21
N_FEATURES = (N_HANDS * N_HAND_PTS + len(POSE_IDX) + len(FACE_IDX)) * 3

# Hand slots. MediaPipe assumes a mirrored (selfie) image; our video is NOT mirrored, so its
# "Left" label is the signer's RIGHT hand. Slot 0 = signer's right hand, slot 1 = signer's left.
HAND_SLOT = {"Left": 0, "Right": 1}

MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}

# Model input (PRD 10.2): 32 time steps. Each step = 222 body-relative coordinates plus 2 flags
# saying whether hand slot 0 / slot 1 was detected (a missing hand is stored as zeros).
N_FRAMES = 32
N_SEQ_FEATURES = N_FEATURES + 2

# Left-right mirroring (for augmentation): which saved point swaps with which.
# Pose positions inside POSE_IDX: 0 nose, 1/2 shoulders, 3/4 elbows, 5/6 wrists.
POSE_MIRROR = [0, 2, 1, 4, 3, 6, 5]
# Face-mesh symmetry pairs (standard mesh left/right counterparts); points not listed map to themselves.
_FACE_PAIRS = {70: 300, 63: 293, 105: 334, 66: 296, 107: 336, 33: 263, 133: 362, 159: 386, 145: 374, 61: 291}
_FACE_PARTNER = {**_FACE_PAIRS, **{v: k for k, v in _FACE_PAIRS.items()}}
FACE_MIRROR = [FACE_IDX.index(_FACE_PARTNER.get(i, i)) for i in FACE_IDX]
