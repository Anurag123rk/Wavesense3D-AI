"""3D localization pipeline (Paper 471): record -> preprocess -> sequence models -> evaluation.

Session file format (``.npz``), shared by real recordings and the simulation study:
    t       (F,)        frame times in seconds on a common grid (``rate`` Hz)
    iq      (F, K, 128) int8 raw CSI per node, [imag, real] pairs in ESP-IDF subcarrier order
    valid   (F, K)      bool, False where the node sent no frame (gap)
    rssi    (F, K)      dBm
    label   (F, 3)      ground-truth (x, y, z) in metres, NaN while unlabelled
    posture (F,)        int8: 0 stand, 1 sit, 2 lie, 3 walk, 4 empty room (reference), -1 unknown
    meta    JSON string: room, nodes, rate, session id, source ("real" or "simulated")
"""
POSTURES = ("stand", "sit", "lie", "walk", "empty")
EMPTY = 4
