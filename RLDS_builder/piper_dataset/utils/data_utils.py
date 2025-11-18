import base64
import json
from PIL import Image
import h5py
import numpy as np
import pandas as pd
import re
from collections import OrderedDict
from RLDS_builder.behavior_dataset.utils.conversion_utils import resize_with_pad
from RLDS_builder.behavior_dataset.utils.obs_utils import RGBVideoLoader, DepthVideoLoader

import logging
logger = logging.getLogger(__name__)
IMAGE_SIZE = 256
PIPER_CAMERA_NAMES = {
    "head": "observation/main_image",
    "wrist": "observation/wrist_image",
}
HEAD_RESOLUTION = (720, 720)
WRIST_RESOLUTION = (480, 480)
