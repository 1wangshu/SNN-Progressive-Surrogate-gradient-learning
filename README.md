## Introduction

This project focuses on learning the data processing, training, and validation pipeline of **Spiking Neural Networks (SNNs)**. 
The network architecture is adapted from the **STBP (Spatio-Temporal Backpropagation)** framework, and further optimized using a novel progressive surrogate gradient approach for backpropagation in spiking neural networks. This improves the recognition performance of spiking neural networks across different datasets, including both conventional datasets and dynamic vision datasets.

> **Note**: The early training of this project was carried out on Google Colab, therefore the code was initially written in Jupyter notebooks.


## Progressive Surrogate gradient learning

In SNN training, it can be seen that there is a gap between the surrogate gradient and actual gradient, which leads to information loss and final accuracy reduction. To this end, we propose an progressive gradient substitution learning algorithm of SNNs by considering the update speed of the net-work and the accuracy of the gradient. We introduce two dynamic parameters, the specific formulas and their derivation processes can be referred to in the paper *A Progressive Surrogate Gradient Learning for Memristive SNN*.

![Progressive Surrogate gradient learning](images/gradient.jpg)

*Figure : The  schematic diagram of the progressive surrogate funtion.*

## Neural Network Training

1. **DVS Dataset**  

code folder: `network_training/STBP-DVS`

Neuromorphic datasets are widely used as training benchmarks by SNN.

![DVS128 Gesture Dataset](images/dvs128.jpg)

*Figure : The  schematic diagram of the DVS128 Gesture Dataset.*

You can download the DVS128 Gesture Dataset https://opendatalab.com/OpenDataLab/DVS128_Gesture , and then put them into assigned folder.

2. **NMNIST Dataset**  

code folder: `network_training/STBP-NMNIST`
