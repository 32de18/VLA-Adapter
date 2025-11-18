# 环境准备

conda activate vla-adapter

# Install behavior for server deploy 
cd $PATH_TO_BEHAVIOR_1K
pip install -e bddl
pip install -e OmniGibson[eval]

cd $PATH_TO_vla-adapter
pip install -e .


# Install for RLDS dataset: tensorflow, tensorflow_datasets, tensorflow_hub, apache_beam
pip install tensorflow_hub apache_beam

根据torch和cuda版本安装torch-cluster
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.2.0+cu121.html

# 使用RLDS的数据转换
tfds build --overwrite --data_dir /home/lijiawei/VLA-Adapter/data/behavior_turn_on_radio1 --beam_pipeline_options="direct_running_mode=multi_processing,direct_num_workers=10" > tfds_logs/behavior.log 2>&1 &


# 训练命令
data_name=behavior_turn_on_radio

CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nnodes 1 --nproc-per-node 4 vla-scripts/finetune.py \
--vlm_path pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b \
--config_file_path pretrained_models/configs \
--data_root_dir data/behavior_turn_on_radio1 \
--dataset_name $data_name \
--run_root_dir outputs \
--use_film False \
--num_images_in_input 3 \
--use_proprio True \
--use_lora True \
--use_fz False \
--use_minivlm True \
--image_aug True \
--num_steps_before_decay 150000 \
--max_steps 150005 \
--save_freq 2000 \
--save_latest_checkpoint_only False \
--merge_lora_during_training True \
--batch_size 4 \
--grad_accumulation_steps 4 \
--learning_rate 2e-4 \
--lora_rank 64 \
--use_pro_version True \
--wandb_entity "ljw_vla" \
--wandb_project "$data_name" \
--run_id_note VLA-Adapter--behavior_turn_on_radio--$current_time \
> logs/VLA-Adapter--behavior_turn_on_radio--$current_time.log 2>&1 &


# merge lora 命令

python vla-scripts/merge_lora_weights_and_save.py --vlm_path pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b   --lora_finetuned_checkpoint_dir /home/lijiawei/VLA-Adapter/outputs/configs--6000_chkpt   --use_minivla True

# eval命令 /home/lijiawei/VLA-Adapter/outputs/configs--6000_chkpt 
python vla-scripts/deploy.py \
  --pretrained_checkpoint /home/lijiawei/VLA-Adapter/outputs/configs+behavior_turn_on_radio+b16+lr-0.0002+lora-r64+dropout-0.0--image_aug--VLA-Adapter--behavior_turn_on_radio----4500_chkpt\
  --use_l1_regression True \
  --use_film False \
  --num_images_in_input 3 \
  --use_proprio True \
  --center_crop True \
  --use_pro_version True \
  --unnorm_key behavior_turn_on_radio \
  > eval_logs/behavior-6000--chkpt.log 2>&1 &