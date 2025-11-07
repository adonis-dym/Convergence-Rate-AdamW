# AdamW Convergence Rate Experiments

This repository contains the source code and results for the paper "On the $\mathcal{O}\left(\frac{\sqrt{d}}{K^{1/4}}\right)$ Convergence Rate of AdamW Measured by $\ell_1$ Norm", currently submitted to the Journal of Machine Learning Research (JMLR). It includes detailed analyses of the AdamW optimizer and its Nesterov-accelerated variant, NAdamW. Prior to this submission, our previous work on AdamW was accepted at NeurIPS 2025.

📄 [View Paper](https://arxiv.org/pdf/2505.11840)

## Code Organization
There are 3 main folders in this repository, `cifar`, `ImageNet`, and `language_tasks`, which contain the code for the experiments on CIFAR-100, ImageNet, and GPT-2, respectively. For each task, we have wrapped the entry commands for both optimizers in the file `run.sh`. You can easily reproduce the results by running them. 

## Plot Scripts
The scripts for generating the figures in our paper are also included as `jmlr_plot_loss.py`, `jmlr_plot_ratio.py`, `jmlr_plot_infnorm.py`, and `jmlr_plot_noise_magnitude.py`. We also wrap the overall command for generating these plots in the `plot_all.sh` file.

Note that in the NeurIPS 2025 version, each figure contains only a single curve for AdamW, whereas the current version includes both AdamW and NAdamW results. The experimental settings are identical except for the optimizer. Ignoring layout and coloring differences, the scripts provided here are sufficient to reproduce the figures in both versions of our paper.

## Results
Our training scripts automatically save the results to the corresponding subfolders. For CIFAR-100 and ImageNet tasks, they are named as `exp_results`; For the GPT-2 task, it is named as `checkpoints`. We include the original data used to produce the plots, along with the corresponding generated PDFs.

## Citation
If you find this code useful, please consider citing our paper:

```bibtex
@article{li2025frac,
  title={On the O(sqrt(d)/T^(1/4)) Convergence Rate of AdamW Measured by l_1 Norm},
  author={Li, Huan and Dong, Yiming and Lin, Zhouchen},
  journal={arXiv preprint arXiv:2505.11840},
  year={2025}
}
```


