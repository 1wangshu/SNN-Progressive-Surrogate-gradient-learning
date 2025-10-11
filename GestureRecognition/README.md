# Gesture Recognition Project Documentation

## 📝 Project Overview
This project consists of the following main steps:
1. Data preprocessing and dataset generation
2. Building and training the SNN model

## 🔍 Detailed Steps

### 📊 Step 1: Data Preprocessing and Dataset Generation

#### 🗄️ Dataset Introduction
The gesture dataset used in this project is collected using the speck2bTiny Board. The metadata is stored in the 'GestureData' folder as '.bin' files, and the corresponding timestamp and label information is recorded in '.csv' files.

Data Processing Workflow:
1. Read metadata and convert it to 'nd array' format
2. Extract data according to the corresponding '.csv' file
3. Slice the data by 'time' or 'count'
4. Accumulate each segment into a frame and convert it to a tensor

#### 💻 Dataset Generation Commands
```bash
# Generate data
python generate_data.py

# Split into training and test sets
# Code example:
from torch.utils.data import random_split
train_set, test_set = random_split(GestureDataset_instance, 
                                  [int(len(GestureDataset_instance)*0.7), 
                                   len(GestureDataset_instance)-int(len(GestureDataset_instance)*0.7)])
```


## 📝 Introduction

1. CNN to SNN Conversion: First train a model on CNN, then convert it to an SNN model using sinabs.from_model. The RELU function layer of CNN models and the IAF spiking neuron layer of SNNs have similarities; both can be regarded as activation functions with positive feedback on inputs. Therefore, the conversion model replaces RELU layers with IAF layers.
However, the converted SNN model has a smaller response to the weights trained by the original CNN model, which may result in difficulty accumulating information and triggering no spike output. Therefore, it is necessary to optimize the weights by scaling them up as a whole. The scaling parameter needs to be adjusted through testing, and appropriate parameters can achieve nearly lossless accuracy.
Notes:
(1) Since CNN inputs can only be 4D, this method can only use frame data as input data for training. However, both frame data and raster data can be used to test the converted SNN model.
(2) When optimizing weights, a larger scaling factor corresponds to more synaptic operations and higher power consumption in the converted SNN model.
Advantages: Faster training; higher accuracy, nearly lossless conversion with appropriate parameters.
Disadvantages: Cannot perform simulation training on raster; cannot control the number of spikes in each layer, excessive spike firing may cause lag when deployed on hardware.
2. BPTT (Backpropagation Through Time)
Directly build an SNN model for training, using BPTT and built-in surrogate gradient functions to complete the backpropagation supervised training algorithm of the SNN model in the time domain. You can use sinabs to directly build an SNN model with IAF layers, or first build a CNN and then convert it to an SNN model using from_model for training. The latter method is generally used because it allows comparison of CNN and SNN performance.
To control the number of spikes, synop loss is added to the loss function during training.
Notes:
(1) During training, since SNN neurons have state memory, the neuron states must be reset at the beginning of each epoch.
(2) Before inputting raster data, its dimensions should be reshaped to [batch*time, 2, 128, 128], and after output, reshaped to [batch, time, n].
Advantages: Can handle 5D input data; can control the number of spikes in each layer, which means it is more suitable for deployment on hardware, and lower synaptic operations correspond to lower power consumption.
Disadvantages: Lower accuracy; longer training time.
3. Notes
(1) When using from_model to convert the model, for the batch parameter, CNN2SNN can be specified arbitrarily; however, in valid and deploy scripts, when building the SNN model and reading pre-trained model parameters, the specified batch must be the same as the model batch used during previous training, otherwise an error will occur.
(2) When reading weights, use model; when deploying and passing the model, use model.spiking_model.