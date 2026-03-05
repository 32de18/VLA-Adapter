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

try:
    import av
    USE_PYAV = True
except ImportError:
    USE_PYAV = False
    print("Warning: PyAV not installed, falling back to OpenCV (may fail for AV1 videos)")

from RLDS_builder.piper_dataset.utils.data_utils import PIPER_CAMERA_NAMES

# Change following parameters to match your dataset
IMAGE_SIZE = 256
NUM_ACTIONS_CHUNK = 30
ACTION_DIM = 7
STATE_DIM = 7
DATA_ROOT = "/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_Transformed_dimen_1"

# Task instructions from tasks.parquet
TASK_INSTRUCTIONS = {
    0: "Pick a bottle of Meizhiyuan",
    1: "Pick a bottle of IcePeak",
    2: "Pick a bottle of PepsiCola",
    3: "Pick a bottle of Nongfu Pure Water",
    4: "Pick a bottle of Sprite",
    5: "Pick a bottle of CocaCola",
}


class piper_pick_water(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for piper pick water/drinks dataset."""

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
                        ) for obs_key in list(PIPER_CAMERA_NAMES.keys())},
                        'state': tfds.features.Tensor(
                            shape=(STATE_DIM,),
                            dtype=np.float32,
                            doc='Robot joint state (6D joints + gripper).',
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
        # Load parquet file to get episode information
        parquet_path = os.path.join(DATA_ROOT, "data/chunk-000/file-000.parquet")
        df = pd.read_parquet(parquet_path)

        # Get unique episode indices
        episode_ids = sorted(df['episode_index'].unique())

        print(f"Found {len(episode_ids)} training episodes")

        return {
            tfds.Split.TRAIN: self._generate_examples(episode_ids, df),
        }

    def _generate_examples(self, episode_ids, df):
        """Yields episodes for list of episode IDs."""
        # Load videos - they are stored as file-XXX.mp4, each file contains multiple episodes
        video_front_dir = os.path.join(DATA_ROOT, "videos/observation.images.front/chunk-000")
        video_wrist_dir = os.path.join(DATA_ROOT, "videos/observation.images.wrist/chunk-000")

        # Get all video files
        front_video_files = sorted(glob.glob(os.path.join(video_front_dir, "*.mp4")))
        wrist_video_files = sorted(glob.glob(os.path.join(video_wrist_dir, "*.mp4")))

        print(f"Loading {len(front_video_files)} front video files...")

        # Load all frames from all videos
        all_front_frames = []
        for video_path in front_video_files:
            frames = self._load_video_frames(video_path)
            if frames is not None:
                all_front_frames.extend(frames)
                print(f"  Loaded {len(frames)} frames from {os.path.basename(video_path)}")
            else:
                print(f"  Failed to load {os.path.basename(video_path)}")

        print(f"Loading {len(wrist_video_files)} wrist video files...")

        all_wrist_frames = []
        for video_path in wrist_video_files:
            frames = self._load_video_frames(video_path)
            if frames is not None:
                all_wrist_frames.extend(frames)
                print(f"  Loaded {len(frames)} frames from {os.path.basename(video_path)}")
            else:
                print(f"  Failed to load {os.path.basename(video_path)}")

        print(f"Total front frames: {len(all_front_frames)}, wrist frames: {len(all_wrist_frames)}")

        for episode_id in episode_ids:
            try:
                # Get data for this episode
                episode_df = df[df['episode_index'] == episode_id].sort_values('frame_index')

                if len(episode_df) == 0:
                    print(f"No data for episode {episode_id}")
                    continue

                # Get task index to determine instruction
                task_idx = episode_df['task_index'].iloc[0]
                instruction = TASK_INSTRUCTIONS.get(task_idx, "Pick a bottle")

                # Get global indices for this episode
                global_indices = episode_df['index'].values

                actions = np.stack(episode_df['action'].values)
                states = np.stack(episode_df['observation.state'].values)

                # Get frames for this episode using global indices
                episode_front_frames = []
                episode_wrist_frames = []

                for idx in global_indices:
                    if idx < len(all_front_frames):
                        episode_front_frames.append(all_front_frames[idx])
                    if idx < len(all_wrist_frames):
                        episode_wrist_frames.append(all_wrist_frames[idx])

                if len(episode_front_frames) != len(actions) or len(episode_wrist_frames) != len(actions):
                    print(f"Frame count mismatch for episode {episode_id}: front={len(episode_front_frames)}, wrist={len(episode_wrist_frames)}, actions={len(actions)}")
                    # Use minimum length
                    min_len = min(len(actions), len(states), len(episode_front_frames), len(episode_wrist_frames))
                    if min_len == 0:
                        print(f"Skipping episode {episode_id} due to zero frames")
                        continue
                    actions = actions[:min_len]
                    states = states[:min_len]
                    episode_front_frames = episode_front_frames[:min_len]
                    episode_wrist_frames = episode_wrist_frames[:min_len]

                # Create episode steps
                episode = []
                for i in range(len(actions)):
                    episode.append({
                        'observation': {
                            'head': episode_front_frames[i].astype(np.uint8),
                            'wrist': episode_wrist_frames[i].astype(np.uint8),
                            'state': states[i].astype(np.float32),
                        },
                        'action': actions[i].astype(np.float32),
                        'language_instruction': instruction,
                    })

                sample = {
                    'steps': episode,
                    'episode_metadata': {
                        'file_path': os.path.join(DATA_ROOT, f"episode_{episode_id}"),
                    }
                }

                yield str(episode_id), sample

            except Exception as e:
                print(f"Error processing episode {episode_id}: {e}")
                import traceback
                traceback.print_exc()
                continue

    def _load_video_frames_pyav(self, video_path):
        """Load all frames from a video file using PyAV (supports AV1)."""
        try:
            container = av.open(video_path)
            frames = []
            
            for frame in container.decode(video=0):
                # Convert to numpy array (RGB)
                img = frame.to_ndarray(format='rgb24')
                # Resize to expected size
                img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
                frames.append(img)
            
            container.close()
            
            if len(frames) == 0:
                return None
            
            return frames
        except Exception as e:
            print(f"Error loading video {video_path} with PyAV: {e}")
            return None

    def _load_video_frames_cv2(self, video_path):
        """Load all frames from a video file using OpenCV."""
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
            print(f"Error loading video {video_path} with OpenCV: {e}")
            return None

    def _load_video_frames(self, video_path):
        """Load all frames from a video file."""
        if USE_PYAV:
            return self._load_video_frames_pyav(video_path)
        else:
            return self._load_video_frames_cv2(video_path)
