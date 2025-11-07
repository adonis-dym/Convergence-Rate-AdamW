# AdamW Script
python -m torch.distributed.launch --nproc_per_node=8 --master_port=2347 train.py --config exp_results/res50-adamw/nobce-lr3e-3-wd0.1-90epochs-seed42/args.yaml
# NAdamW Script
python -m torch.distributed.launch --nproc_per_node=8 --master_port=2347 train.py --config exp_results/res50-nadamw/nobce-lr3e-3-wd0.1-90epochs-seed42-tau0.9/args.yaml