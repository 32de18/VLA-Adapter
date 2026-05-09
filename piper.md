# 环境准备

conda activate vla-adapter

# Install for RLDS dataset: tensorflow, tensorflow_datasets, tensorflow_hub, apache_beam

pip install tensorflow_hub apache_beam

根据torch和cuda版本安装torch-cluster
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

# 使用RLDS的数据转换

# 旧版本数据集

tfds build --overwrite --data_dir /home/lijiawei/VLA-Adapter/data/piper_pick_cocacola

# 新版本数据集 (推荐使用)

cd /home/lijiawei/VLA-Adapter/RLDS_builder/piper_dataset/piper_pick_cocacola_eef
tfds build --overwrite --data_dir /home/lijiawei/VLA-Adapter/data/piper_pick_cocacola_eef1

# piper数据集 v3.0版本的lerobot数据

cd RLDS_builder/piper_dataset/piper_pick_water
tfds build

# Debug模式 - 只处理少量数据用于调试

tfds build --overwrite --data_dir /home/lijiawei/VLA-Adapter/data/piper_pick_cocacola_eef1 --max_examples_per_split 10

# 训练命令 - 使用新版本数据集 piper_pick_water

data*name=piper_pick_water
current_time=$(date +"%Y%m%d*%H%M%S")

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --standalone --nnodes 1 --nproc-per-node 8 vla-scripts/finetune.py \
--vlm_path pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b \
--config_file_path pretrained_models/configs \
--data_root_dir /home/lijiawei/tensorflow_datasets \
--dataset_name $data_name \
--run_root_dir outputs \
--use_film False \
--num_images_in_input 2 \
--use_proprio True \
--use_lora True \
--use_fz False \
--use_minivlm True \
--image_aug True \
--num_steps_before_decay 10000 \
--max_steps 30000 \
--save_freq 4000 \
--save_latest_checkpoint_only False \
--merge_lora_during_training True \
--batch_size 4 \
--grad_accumulation_steps 4 \
--learning_rate 2.5e-5 \
--lora_rank 64 \
--use_pro_version True \
--wandb_entity "ljw_vla" \
--wandb_project "VLAAdapter_piper" \
--wandb_name "VLA-Adapter--piper_pick_water--$current_time" \
--run_id_note VLA-Adapter--piper_pick_water--$current_time \

> logs/VLA-Adapter--piper_pick_cocacola_eef--$current_time.log 2>&1 &

# merge lora 命令

python vla-scripts/merge_lora_weights_and_save.py --vlm_path pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b --lora_finetuned_checkpoint_dir /home/lijiawei/VLA-Adapter/outputs/configs--6000_chkpt --use_minivla True

# eval命令 /home/lijiawei/VLA-Adapter/outputs/configs--6000_chkpt

python vla-scripts/deploy.py \
 --pretrained_checkpoint /home/lijiawei/VLA-Adapter/outputs/configs+piper_pick_cocacola_eef+b16+lr-0.0002+lora-r64+dropout-0.0--image_aug--VLA-Adapter--piper_pick_cocacola_eef--20251119_054037--10000_chkpt\
 --use_l1_regression True \
 --use_film False \
 --num_images_in_input 2 \
 --use_proprio True \
 --center_crop True \
 --use_pro_version True \
 --unnorm_key piper_pick_cocacola_eef \

> eval_logs/piper_pick_cocacola_eef-6000--chkpt.log 2>&1 &
