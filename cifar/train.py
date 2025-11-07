import pickle
import argparse
import time
import math
import torch
import wandb
from NAdamW import NAdamW
import torch.nn as nn
from tqdm import tqdm
from conf import settings
from utils import get_network, get_training_dataloader, get_test_dataloader


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# globals for successive‑iteration Lipschitz estimate
prev_grad_global = None
prev_params_global = None

def train(epoch):
    global prev_grad_global, prev_params_global

    start = time.time()
    net.train()
    training_loss = 0.0
    total = 0
    correct = 0

    # First loop for training update with progress bar
    progress_bar_train = tqdm(enumerate(cifar_training_loader), total=len(cifar_training_loader), desc=f'Epoch {epoch} Training')
    for batch_index, (images, labels) in progress_bar_train:
        images = images.cuda()
        labels = labels.cuda()

        outputs = net(images)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()  # Zero the gradients after update

        training_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Update progress bar with training loss
        progress_bar_train.set_postfix(loss=training_loss)

    # Zero the training loss for next accumulation
    training_loss = 0.0

    # Second loop for computing full gradient with progress bar
    progress_bar_grad = tqdm(enumerate(cifar_training_loader), total=len(cifar_training_loader), desc=f'Epoch {epoch} Gradient Accumulation')
    for batch_index, (images, labels) in progress_bar_grad:
        images = images.cuda()
        labels = labels.cuda()

        outputs = net(images)
        loss = loss_function(outputs, labels)
        loss.backward()  # Accumulate gradients over all batches
        training_loss += loss.item()

        # Capture stochastic gradient at the first batch
        if batch_index == 0:
            stochastic_grad = torch.cat([
                p.grad.clone().detach().view(-1)
                for p in net.parameters() if p.grad is not None
            ]) / images.size(0)  # Normalize by batch size

        progress_bar_grad.set_postfix(loss=training_loss)

    # Compute gradient norms
    true_grad = torch.cat([p.grad.view(-1) for p in net.parameters() if p.grad is not None]) / 50000
    grad_l1_norm, grad_l2_norm = true_grad.norm(1), true_grad.norm(2)
    gradient_norm_ratio = (grad_l1_norm / grad_l2_norm).item()

    # Noise-related metrics
    noise = stochastic_grad - true_grad
    noise_l1_norm, noise_l2_norm = noise.norm(1), noise.norm(2)
    # Compute model L-inf norm
    model_linf_norm = max(torch.norm(p, float('inf')).item() for p in net.parameters() if p.requires_grad)

    # Lipschitz estimate between successive parameter sets
    flat_params = torch.cat([p.data.view(-1) for p in net.parameters() if p.requires_grad])
    if prev_grad_global is not None and prev_params_global is not None:
        num = (true_grad - prev_grad_global).norm(2)
        denom = (flat_params - prev_params_global).norm(2)
        lipschitz_est = (num / denom).item()
    else:
        assert not epoch # epoch == 0
        lipschitz_est = float('nan')

    # update globals for next epoch
    prev_grad_global = true_grad.clone().detach()
    prev_params_global = flat_params.clone().detach()
    optimizer.zero_grad()  # Clear gradients after full computation
    scheduler.step()

    finish = time.time()
    average_training_loss = training_loss / 50000
    training_accuracy = 100. * correct / total

    print(f'Completed Epoch {epoch}: '
          f'Average Training Loss: {average_training_loss:.4f},\n'
          f'Gradient Norm Ratio: {gradient_norm_ratio:.6f},\n'
          f'Gradient L1 Norm: {grad_l1_norm:.6f},\n'
          f'Gradient L2 Norm: {grad_l2_norm:.6f},\n'
          f'Noise L1 Norm: {noise_l1_norm:.6f},\n'
          f'Noise L2 Norm: {noise_l2_norm:.6f},\n'
          f'Model L-inf Norm: {model_linf_norm:.6f},\n'
          f'Lipschitz Estimate: {lipschitz_est: .6f},\n'
          f'Accuracy: {training_accuracy:.2f}%,\n'
          f'Time: {finish - start:.2f}s')

    return average_training_loss, gradient_norm_ratio, grad_l1_norm, grad_l2_norm, \
            noise_l1_norm, noise_l2_norm, model_linf_norm, training_accuracy, lipschitz_est


def evaluate(epoch):
    net.eval()
    correct = 0.0
    total = 0

    with torch.no_grad():
        for n_iter, (image, label) in enumerate(cifar_test_loader):
            if args.gpu:
                image = image.cuda()
                label = label.cuda()

            output = net(image)
            _, predicted = output.max(1)

            total += label.size(0)
            correct += predicted.eq(label).sum().item()

    accuracy = correct / total
    print(f'Epoch {epoch} Evaluation Accuracy: {accuracy:.4f}')
    return accuracy


if __name__ == '__main__':
    # training settings:
    # cifar100 + resnet50 (sqrt=5059): batch_size=2048, lr=1e-4, 4 gpus
    # cifar100 + resnet101 (sqrt=6670): batch_size=2048, lr=1e-4, 4 gpus
    # cifar100 + resnet152 (sqrt=7746): batch_size=2048, lr=1e-4, 6 gpus
    parser = argparse.ArgumentParser()
    parser.add_argument('-net', type=str, default='resnet101', help='net type')
    parser.add_argument('-gpu', action='store_true',
                        default=True, help='use gpu or not')
    parser.add_argument('-b', type=int, default=2048,
                        help='batch size for dataloader')
    parser.add_argument('-lr', type=float, default=1e-4,
                        help='initial learning rate')
    parser.add_argument('-wd', type=float, default=0.01,
                        help='weight decay')
    parser.add_argument('-momentum', type=float, default=0.9, help='momentum parameter for SGD and RMSProp')
    parser.add_argument('-dataset', type=str, default='CIFAR10',
                        choices=['CIFAR10', 'CIFAR100'], help='Dataset type')
    parser.add_argument('-tau', type=float, default=0.9, help='Look-ahead coefficient for NAdamW optimizer')
    parser.add_argument('-optimizer', '-opt', type=str, default='adamw', help='Optimizer type')
    parser.add_argument('-seed', type=int, default=42, help='random seed')

    args = parser.parse_args()
    print(args)

    torch.manual_seed(args.seed)

    info_list = [args.dataset, args.net, args.optimizer,
                 'bs'+str(args.b), 'lr'+str(args.lr), 'wd'+str(args.wd), 'seed'+str(args.seed), 'tau'+str(args.tau)]
    if args.net.startswith('vit'):
        info_list.insert(0, 'pretrain')
    
    run_name = '_'.join(info_list)
    save_file = run_name + '.pkl'
    wandb.init(project='cifar_training', name=run_name)
    print(f'Training statistics will be saved to {save_file}')

    net = get_network(args).cuda()
    # print(net)
    total_params = count_parameters(net)
    print(f"Parameter numbers: {total_params}")
    print(f"Square root of parameter numbers: {math.sqrt(total_params)}")
    # exit()
    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs for training.")
        net = nn.DataParallel(net)
    else:
        print(f"Using a single GPU for training.")

    cifar_training_loader = get_training_dataloader(
        dataset_type=args.dataset,
        num_workers=8,
        batch_size=args.b,
        shuffle=True,
        arch=args.net
    )
    # print('Transforms:', cifar_training_loader.dataset.transform)
    cifar_test_loader = get_test_dataloader(
        dataset_type=args.dataset,
        num_workers=8,
        batch_size=args.b,
        shuffle=True,
        arch=args.net
    )

    loss_function = nn.CrossEntropyLoss(reduction='sum')

    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=args.lr, weight_decay=args.wd)
    elif args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(
            net.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.wd)
    elif args.optimizer == 'nadamw':
        optimizer = NAdamW(
            net.parameters(), lr=args.lr, weight_decay=args.wd, tau=args.tau)
    else:
        raise ValueError(f'Invalid optimizer: {args.optimizer}')
    print(optimizer)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=settings.EPOCH)

    (average_training_losses, gradient_norm_ratios, grad_l1_norms, grad_l2_norms,
     noise_l1_norms, noise_l2_norms, model_linf_norms, training_accs,
     lip_estimates) = ([] for _ in range(9))

    for epoch in range(settings.EPOCH):
        (average_training_loss, gradient_norm_ratio, grad_l1_norm, grad_l2_norm,
         noise_l1_norm, noise_l2_norm, model_linf_norm, training_accuracy,
         lipschitz_est) = train(epoch)

        average_training_losses.append(average_training_loss)
        gradient_norm_ratios.append(gradient_norm_ratio)
        grad_l1_norms.append(grad_l1_norm)
        grad_l2_norms.append(grad_l2_norm)
        noise_l1_norms.append(noise_l1_norm)
        noise_l2_norms.append(noise_l2_norm)
        model_linf_norms.append(model_linf_norm)
        training_accs.append(training_accuracy)
        lip_estimates.append(lipschitz_est)

        # wandb log
        wandb.log({
            'Average Training Loss': average_training_loss,
            'Gradient Norm Ratio': gradient_norm_ratio,
            'Gradient L1 Norm': grad_l1_norm,
            'Gradient L2 Norm': grad_l2_norm,
            'Noise L1 Norm': noise_l1_norm,
            'Noise L2 Norm': noise_l2_norm,
            'Model L-inf Norm': model_linf_norm,
            'Training Accuracy': training_accuracy,
            'Lipschitz Estimate': lipschitz_est
        })

        # accuracy = evaluate(epoch)
        # eval_accs.append(accuracy)

    training_data = {
        'average_training_losses': average_training_losses,
        'gradient_norm_ratios': gradient_norm_ratios,
        'grad_l1_norms': grad_l1_norms,
        'grad_l2_norms': grad_l2_norms,
        'noise_l1_norms': noise_l1_norms,
        'noise_l2_norms': noise_l2_norms,
        'model_linf_norms': model_linf_norms,
        'training_accuracy': training_accs,
        'lipschitz_estimates': lip_estimates,
        'args': vars(args),  # Save the args as a dictionary
    }

    with open(save_file, 'wb') as f:
        pickle.dump(training_data, f)

    print('Training statistics has been saved to {}'.format(save_file))
