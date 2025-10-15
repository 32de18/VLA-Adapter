import sys
import os
# 添加项目根目录到 Python 路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from typing import Iterator, Tuple, Any
import glob
import numpy as np
import tensorflow_datasets as tfds

from RLDS_builder.behavior_dataset.utils.data_utils import create_episode_from_video, ROBOT_CAMERA_NAMES

# Change following parameters to match your dataset
IMAGE_SIZE = 256
NUM_ACTIONS_CHUNK = 10
ACTION_DIM = 23
STATE_DIM = 23
TRAIN_DATA_PATH = "/home/lijiawei/.cache/huggingface/hub/datasets--behavior-1k--2025-challenge-demos/snapshots/f3d540be9b19e75fc80216bab7f75ab9604a9829/videos/task-0000/observation.images.rgb.head"
VAL_DATA_PATH = ""
INSTRUCTION = "turn on radio"


class behavior_turn_on_radio(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for behavior turn on radio dataset."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {
      '1.0.0': 'Initial release.',
    }

    def _info(self) -> tfds.core.DatasetInfo:
        """Dataset metadata (homepage, citation,...)."""
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                'steps': tfds.features.Dataset({
                    'observation': tfds.features.FeaturesDict({
                        **{obs_key: tfds.features.Image(
                            shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
                            dtype=np.uint8,
                            encoding_format='jpeg',
                            doc=f'{obs_key.replace("_", " ").title()} RGB observation.',
                        ) for obs_key in list(ROBOT_CAMERA_NAMES.keys())},
                        'state': tfds.features.Tensor(
                            shape=(STATE_DIM,),
                            dtype=np.float32,
                            doc='Robot joint state (7D left arm + 7D right arm).',
                        ),
                    }),
                    'action': tfds.features.Tensor(
                        shape=(ACTION_DIM,),
                        dtype=np.float32,
                        doc='Robot arm action.',
                    ),
                    'discount': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Discount if provided, default to 1.'
                    ),
                    'reward': tfds.features.Scalar(
                        dtype=np.float32,
                        doc='Reward if provided, 1 on final step for demos.'
                    ),
                    'is_first': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on first step of the episode.'
                    ),
                    'is_last': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode.'
                    ),
                    'is_terminal': tfds.features.Scalar(
                        dtype=np.bool_,
                        doc='True on last step of the episode if it is a terminal step, True for demos.'
                    ),
                    'language_instruction': tfds.features.Text(
                        doc='Language Instruction.'
                    ),
                }),
                'episode_metadata': tfds.features.FeaturesDict({
                    'file_path': tfds.features.Text(
                        doc='Path to the original data file.'
                    ),
                }),
            }))

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        """Returns SplitGenerators."""
        suffix = "mp4"
        
        if TRAIN_DATA_PATH:
            train_paths = glob.glob(f"{TRAIN_DATA_PATH}/*.{suffix}")
            print(f"Found {len(train_paths)} training episodes")
        else:
            train_paths = []
        
        return {
            tfds.Split.TRAIN: self._generate_examples(train_paths),
        }
    
    def _generate_examples(self, paths):
        """Yields episodes for list of data paths."""
        for episode_path in paths:
            try:
                episode = create_episode_from_video(episode_path, INSTRUCTION)
                if episode is None:
                    continue  # Skip None examples
                
                sample = {
                    'steps': episode,
                    'episode_metadata': {
                        'file_path': episode_path,
                    }
                }
                
                yield episode_path, sample
                
            except Exception as e:
                print(f"Error processing {episode_path}: {e}")
                continue  # Skip failed examples