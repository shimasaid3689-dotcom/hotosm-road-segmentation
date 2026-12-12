"""Road centreline extraction from satellite tiles.

Code for the HOTOSM African Highway Segmentation challenge (Zindi, 2026): a
U-Net with an ImageNet-pretrained encoder predicts a road mask, and the mask is
vectorised into WKT ``MultiLineString`` geometry for submission.
"""

from roads.config import TrainConfig, VectorizeConfig

__all__ = ["TrainConfig", "VectorizeConfig"]
__version__ = "1.0.0"
