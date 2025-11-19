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
import cv2
import pandas as pd

from RLDS_builder.piper_dataset.utils.data_utils import PIPER_CAMERA_NAMES

# Change following parameters to match your dataset
IMAGE_SIZE = 256
NUM_ACTIONS_CHUNK = 30
ACTION_DIM = 7
STATE_DIM = 7
DATA_ROOT = "/home/lijiawei/vla_data/tianqirobotics/Pick_Coca_Cola_Dataset_Subsampled_eef"
INSTRUCTION = "pick a bottle of Coca Cola"


class piper_pick_cocacola_eef(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for piper pick Coca Cola dataset."""

    VERSION = tfds.core.Version('1.0.1')
    RELEASE_NOTES = {
      '1.0.1': 'Add eef version.',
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
                        ) for obs_key in list(PIPER_CAMERA_NAMES.keys())},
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
        # Find all episode files from camera one
        video_dir = os.path.join(DATA_ROOT, "videos/chunk-000/observation.images.one")
        episode_files = sorted(glob.glob(f"{video_dir}/*.mp4"))
        
        # Extract episode IDs
        episode_ids = []
        for video_path in episode_files:
            basename = os.path.basename(video_path)
            # Extract episode number from filename like "episode_000000.mp4"
            episode_id = basename.replace("episode_", "").replace(".mp4", "")
            episode_ids.append(episode_id)
        
        print(f"Found {len(episode_ids)} training episodes")
        
        return {
            tfds.Split.TRAIN: self._generate_examples(episode_ids),
        }
    
    def _generate_examples(self, episode_ids):
        """Yields episodes for list of episode IDs."""
        for episode_id in episode_ids:
            try:
                # Construct paths
                video_one_path = os.path.join(DATA_ROOT, f"videos/chunk-000/observation.images.one/episode_{episode_id}.mp4")
                video_two_path = os.path.join(DATA_ROOT, f"videos/chunk-000/observation.images.two/episode_{episode_id}.mp4")
                parquet_path = os.path.join(DATA_ROOT, f"data/chunk-000/episode_{episode_id}.parquet")
                
                # Check if all files exist
                if not os.path.exists(video_one_path):
                    print(f"Video one not found: {video_one_path}")
                    continue
                if not os.path.exists(video_two_path):
                    print(f"Video two not found: {video_two_path}")
                    continue
                if not os.path.exists(parquet_path):
                    print(f"Parquet not found: {parquet_path}")
                    continue
                
                # Load parquet data
                df = pd.read_parquet(parquet_path)
                actions = np.stack(df['action'].values)
                states = np.stack(df['observation.state'].values)
                
                # Load videos
                frames_one = self._load_video_frames(video_one_path)
                frames_two = self._load_video_frames(video_two_path)
                
                if frames_one is None or frames_two is None:
                    print(f"Failed to load videos for episode {episode_id}")
                    continue
                
                # Ensure all data has the same length
                min_len = min(len(actions), len(states), len(frames_one), len(frames_two))
                actions = actions[:min_len]
                states = states[:min_len]
                frames_one = frames_one[:min_len]
                frames_two = frames_two[:min_len]
                
                # Create episode steps
                episode = []
                for i in range(min_len):
                    episode.append({
                        'observation': {
                            'head': frames_one[i].astype(np.uint8),
                            'wrist': frames_two[i].astype(np.uint8),
                            'state': states[i].astype(np.float32),
                        },
                        'action': actions[i].astype(np.float32),
                        'language_instruction': INSTRUCTION,
                    })
                
                sample = {
                    'steps': episode,
                    'episode_metadata': {
                        'file_path': video_one_path,
                    }
                }
                
                yield episode_id, sample
                
            except Exception as e:
                print(f"Error processing episode {episode_id}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    def _load_video_frames(self, video_path):
        """Load all frames from a video file."""
        try:
            cap = cv2.VideoCapture(video_path)
            frames = []
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # Resize to expected size
                frame = cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE))
                frames.append(frame)
            
            cap.release()
            
            if len(frames) == 0:
                return None
            
            return frames
        except Exception as e:
            print(f"Error loading video {video_path}: {e}")
            return None