"""
OpenWAM: A Modular Open-Source Library for Systematic WAM Training, Inference and Deployment.

Open World-Action Model — uses video diffusion as a world model and jointly
generates future video frames + robot actions via flow matching.
"""

__version__ = "0.1.0"

# Prefer this experiment's modules, then the shared OpenWAM runtime.
import os
__path__.append(os.path.join(os.environ["OPENWAM_MAIN"], "openwam"))
