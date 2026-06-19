# cd /home/meituan/workspace/LaVa-VLA
# source venv/policy/bin/activate
# python vla_policy/le-wm/convert_dataset_to_h5.py \
#     --data_dir /data/dataset/datasets_dual_marvin_wuji \
#     --output_h5 /home/meituan/workspace/LaVa-VLA/vla_policy/le-wm/checkpoints/marvin_wuji_home/marvin_wuji.h5 \
#     --vae_ckpt_path vla_policy/DexLatent/Checkpoints/VLA_OfficialLoss_20260607_163023/checkpoint_epoch_20000.pt \
#     --vae_bounds_path vla_policy/DexLatent/Checkpoints/VLA_OfficialLoss_20260607_163023/dataset_bounds.pt


cd vla_policy/le-wm
source .venv/bin/activate
export STABLEWM_HOME=/home/meituan/workspace/LaVa-VLA/vla_policy/le-wm/checkpoints/marvin_wuji_home
python train.py data=marvin_wuji