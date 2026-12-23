# ResNet vs DenseNet vs Inception at Equal Budget

[![tests](https://github.com/ahmed-shaaban0/resnet-densenet-inception-ablation/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmed-shaaban0/resnet-densenet-inception-ablation/actions/workflows/tests.yml)

Shortcuts, dense concatenation and 1×1 reductions: which of these ideas actually earns its place?

Three small networks with almost the same number of parameters (0.69 M ± 1.4 %) are trained under one protocol. Then the defining idea of each family is removed to see what breaks.

![Ablation](assets/ablation.png)

## Results

First 10 classes of CIFAR-100, 5,000 training and 1,000 test images, 20 epochs, AdamW with a cosine schedule, Tesla T4, seed 42. Source: the executed [notebook](notebooks/resnet_densenet_inception_ablation.ipynb).

**Equal parameter budget**

| Model | Params | MACs / image | s / epoch | Peak memory | Test acc | Train − test gap |
|---|---|---|---|---|---|---|
| ResNet-mini | 696,618 | **105.7 M** | **4.5** | **176 MB** | 85.0 % | **3.6 pp** |
| DenseNet-mini | 690,346 | 288.1 M | 7.9 | 1,057 MB | 85.3 % | 5.7 pp |
| Inception-mini | 687,266 | 111.6 M | 4.7 | 399 MB | **86.5 %** | 8.1 pp |

The accuracies are within about one standard error of each other (1.1 pp with 1,000 test images). The cost differences are not: DenseNet needs 2.7× the MACs and 6× the memory of ResNet for the same accuracy.

**Remove the key idea**

| Family | Removed | Params | Test acc | Change |
|---|---|---|---|---|
| ResNet | Shortcuts | −1.5 % | 75.8 % | −9.2 pp |
| DenseNet | Concatenation | +8.1 % | 59.2 % | **−26.1 pp** |
| Inception | 1×1 reductions, same branch widths | +114.5 % | 86.2 % | −0.3 pp |
| Inception | 1×1 reductions, matched budget | +0.0 % | 84.6 % | −1.9 pp |

- **Shortcuts help optimisation, not compute.** The gradient reaching the first convolution after one epoch is 1.65× larger with them.
- **Concatenation is about feature reuse.** The first-layer gradient barely changes without it (1.25 vs 1.21), yet accuracy collapses.
- **1×1 reductions buy efficiency.** Without them, the same accuracy costs 2.1× the parameters and 1.8× the MACs.

**Against pretrained networks**

| Family | Mini, from scratch | Pretrained, head only | Pretrained, fully fine-tuned |
|---|---|---|---|
| ResNet | 85.0 % | 82.5 % | 92.3 % |
| DenseNet | 85.3 % | 86.2 % | **93.9 %** |
| Inception | 86.5 % | 78.4 % | 93.0 % |

Pretrained models used 64×64 inputs and the mini models 32×32, so part of this gap comes from resolution.

<p align="center"><img src="assets/confusion_matrix.png" width="480" alt="Confusion matrix of Inception-mini"></p>

Bear and beaver are the hard pair for every model: 24 to 29 errors that a better architecture does not fix.

## Code

| File | Content |
|---|---|
| [`src/models.py`](src/models.py) | The three mini networks and their ablated versions |
| [`src/counters.py`](src/counters.py) | Parameter and MAC counters based on forward hooks |
| [`tests/`](tests/test_models.py) | Checks that every parameter and MAC count above is reproduced exactly |

```bash
pip install -r requirements.txt
pytest
```

To reproduce the training runs, open the notebook on a Colab GPU. The write-up is in [docs/report.pdf](docs/report.pdf).

## Limitations

Single seed and a small test set, so differences below about 2 pp are not conclusive. The DenseNet ablation also fixes the layer width, so part of its drop may be lost capacity.

## Credits

Team project (4 students) for *Selected Topics in AI*, Cairo University, 2026. My part: the data pipeline, the training loop, the parameter and MAC counters, and the six pretrained runs.
