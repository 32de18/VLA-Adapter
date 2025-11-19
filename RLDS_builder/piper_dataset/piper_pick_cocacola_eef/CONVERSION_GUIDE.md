# Piper Pick Coca Cola Dataset Conversion Guide

## Overview
This dataset builder converts the Pick Coca Cola dataset from the raw format to RLDS (Reinforcement Learning Datasets) format for use with VLA models.

## Dataset Structure

### Source Data Location
```
/home/lijiawei/vla_data/tianqirobotics/Pick_Coca_Cola_Dataset_Subsampled/
├── videos/
│   └── chunk-000/
│       ├── observation.images.one/   # Head camera videos
│       │   ├── episode_000000.mp4
│       │   ├── episode_000001.mp4
│       │   └── ...
│       └── observation.images.two/   # Wrist camera videos
│           ├── episode_000000.mp4
│           ├── episode_000001.mp4
│           └── ...
└── data/
    └── chunk-000/
        ├── episode_000000.parquet    # Action and state data
        ├── episode_000001.parquet
        └── ...
```

### Data Format
- **Videos**: MP4 format, resized to 480x640
- **Parquet files**: Contains columns:
  - `action`: 7D action vectors
  - `observation.state`: 7D state vectors
  - `timestamp`, `frame_index`, `episode_index`, `index`, `task_index`

## Dataset Builder Implementation

### Key Features
1. **Two Camera Views**: 
   - `head`: Main camera view (observation.images.one)
   - `wrist`: Wrist camera view (observation.images.two)

2. **Data Synchronization**: 
   - Automatically aligns video frames with action/state data
   - Uses minimum length to ensure all modalities match

3. **Language Instruction**: 
   - Fixed instruction: "pick a bottle of Coca Cola"

### Configuration Parameters
```python
IMAGE_SIZE1 = 480          # Image height
IMAGE_SIZE2 = 640          # Image width
ACTION_DIM = 7             # Action dimension
STATE_DIM = 7              # State dimension
DATA_ROOT = "/home/lijiawei/vla_data/tianqirobotics/Pick_Coca_Cola_Dataset_Subsampled"
INSTRUCTION = "pick a bottle of Coca Cola"
```

## Usage

### Environment Setup
Use the `vla-adapter` conda environment which has all required dependencies:
```bash
conda activate vla-adapter
```

### Testing the Dataset Builder
```bash
cd /home/lijiawei/VLA-Adapter/RLDS_builder/piper_dataset/piper_pick_cocacola
conda run -n vla-adapter python test_builder.py
```

### Building the RLDS Dataset
```bash
cd /home/lijiawei/VLA-Adapter/RLDS_builder/piper_dataset/piper_pick_cocacola
conda run -n vla-adapter tfds build --overwrite --data_dir /path/to/save/rlds/dataset
```

Example with specific output directory:
```bash
conda run -n vla-adapter tfds build --overwrite --data_dir ~/rlds_datasets/piper_pick_cocacola
```

### Parallel Processing (Optional)
For faster processing with multiple workers:
```bash
export CUDA_VISIBLE_DEVICES=
conda run -n vla-adapter tfds build --overwrite \
  --data_dir /path/to/save/rlds/dataset \
  --beam_pipeline_options="direct_running_mode=multi_processing,direct_num_workers=10"
```

## Dataset Statistics
- Total episodes: 88
- Episode format: Variable length sequences
- Action space: 7D continuous
- State space: 7D continuous
- Image resolution: 480x640x3 (RGB)

## Implementation Details

### Data Loading Pipeline
1. **Episode Discovery**: Scans video directory for episode files
2. **Path Construction**: Builds paths for both camera views and parquet file
3. **Video Loading**: Uses OpenCV to read and process video frames
4. **Data Alignment**: Synchronizes video frames with action/state data
5. **Episode Creation**: Packages all data into RLDS format

### Error Handling
- Skips episodes with missing files
- Handles video loading failures gracefully
- Provides detailed error messages for debugging

## Output Format

The generated RLDS dataset will have the following structure:
```python
{
    'steps': [
        {
            'observation': {
                'head': Image(480, 640, 3),      # Head camera
                'wrist': Image(480, 640, 3),     # Wrist camera
                'state': Tensor(7,)              # Robot state
            },
            'action': Tensor(7,),                # Robot action
            'language_instruction': Text         # Task instruction
        },
        ...
    ],
    'episode_metadata': {
        'file_path': Text                        # Source file path
    }
}
```

## Troubleshooting

### Missing Dependencies
If you encounter import errors, ensure you're using the vla-adapter environment:
```bash
conda activate vla-adapter
pip install opencv-python pandas tensorflow-datasets
```

### Memory Issues
If you run out of memory during conversion:
1. Process fewer episodes at a time
2. Use parallel processing with fewer workers
3. Reduce image resolution if acceptable

### Data Mismatch
If video frames and parquet data don't align:
- Check that episode IDs match across directories
- Verify parquet files contain expected columns
- Ensure video files are not corrupted

## Next Steps

After building the dataset:
1. Verify the dataset loads correctly
2. Check episode lengths and data quality
3. Use the dataset for VLA model training

## Contact
For issues or questions about this dataset builder, please refer to the main RLDS_builder README.
