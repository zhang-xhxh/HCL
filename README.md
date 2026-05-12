# Self-distillation framework via historical collaborative learning for image classification


## Dataset
You can download the datasets from the links below:
+ [cifar100](https://paperswithcode.com/dataset/cifar-100).

please download these datasets to ./data/.

## Environments
Currently, requires following packages
- python 3.8
- CUDA Version: 11.7
- PyTorch 1.11.0
- torchvision 0.10.0
- scikit-learn 1.0.1

## Training & Evaluation
To train the models in paper, run this command:
```train
python main_hcl.py
```