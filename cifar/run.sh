# adamw script
python train.py \
    -dataset CIFAR100 \
    -net resnet50 \
    -b 128 \
    -opt adamw \
    -lr 0.003 \
    -wd 0.01 \
    -seed 42

# nadamw script
python train.py \
    -dataset CIFAR100 \
    -net resnet50 \
    -b 128 \
    -opt nadamw \
    -lr 0.003 \
    -wd 0.01 \
    -tau 1 \
    -seed 42