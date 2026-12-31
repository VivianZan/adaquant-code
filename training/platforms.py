"""GEMM and spatial convolution patterns from Table VI, plus the local GPU."""

DEVICES = {
    "RTX4090": ("sm_89", 1, 16),
    "RTX3060": ("sm_86", 1, 16),
    "OrinNano": ("sm_87", 2, 16),
    "XavierNX": ("sm_72", 2, 16),
    "TX2": ("sm_62", 2, 8),
}


def conv_pattern(platform):
    spatial = 1 if platform in ("RTX3060", "RTX4090") else 2
    return spatial, spatial, 2 if platform == "TX2" else 4
