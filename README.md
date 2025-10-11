# Introduction

This project focuses on learning the data processing, training, and validation pipeline of **Spiking Neural Networks (SNNs)**. 

## 👋 Gesture Recognition Project

1.This project demonstrates how to perform complete data preprocessing on stream gesture data collected by dynamic vision sensors, including data division, position integration, and feature extraction. 

2.In terms of model exploration, two types of SNN models were built: the indirect SNN training method CNN2SNN and the direct training method BPTT (Backpropagation Through Time). The sinabs toolkit was utilized for model construction and model conversion.

3.For model deployment, the best-performing model trained using the BPTT method was deployed on the Speck2b development board from SynSense. The model exhibited excellent performance, accurately recognizing most input gestures with low latency. 

![Gesture Recognition](images/17.jpg)

## 📈 Progressive Surrogate gradient learning


> **Note**: The early training of this project was carried out on Google Colab, therefore the code was initially written in Jupyter notebooks.


In SNN training, it can be seen that there is a gap between the surrogate gradient and actual gradient, which leads to information loss and final accuracy reduction. To this end, we propose an progressive gradient substitution learning algorithm of SNNs by considering the update speed of the net-work and the accuracy of the gradient. We introduce two dynamic parameters, the specific formulas and their derivation processes can be referred to in the paper *A Progressive Surrogate Gradient Learning for Memristive SNN*.

The network architecture is adapted from the **STBP (Spatio-Temporal Backpropagation)** framework, and further optimized using a novel progressive surrogate gradient approach for backpropagation in spiking neural networks. This improves the recognition performance of spiking neural networks across different datasets, including both conventional datasets and dynamic vision datasets.

![Progressive Surrogate gradient learning](images/gradient.jpg)

*Figure : The  schematic diagram of the progressive surrogate funtion.*

### Neural Network Training

1. **DVS Dataset**  

code folder: `network_training/STBP-DVS`

Neuromorphic datasets are widely used as training benchmarks by SNN.

![DVS128 Gesture Dataset](images/dvs128.jpg)

*Figure : The  schematic diagram of the DVS128 Gesture Dataset.*

You can download the DVS128 Gesture Dataset https://opendatalab.com/OpenDataLab/DVS128_Gesture , and then put them into assigned folder.

2. **NMNIST Dataset**  

code folder: `network_training/STBP-NMNIST`

SNNs have a great advantage of processing time in-formation, while Dynamic datasets contain richer temporal information features. We evaluated our network performance by the N-MNIST dataset, which is a dynamic version of the dataset MNIST that is converted using scanning by dynamic vision sensor(DVS). The DVS collected events triggered by pixel intensity changes. The events produce only when the pixel value changes by a user-adjustable threshold, and Each event encodes a pixel's spatial coordinates, reports a change and a time stamp indicating when the change occurred.

![NMNIST](images/25.jpg)
