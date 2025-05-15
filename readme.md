# BeST
This repository is the PyTorch implementation of  "Bi-Level Semantic Transformer for Video Hashing".
<p align="center">
    <img src="./img/Architecture.svg" width="80%">
</p>

This repository contains the implementation of **BeST (Bi-Level Semantic Transformer)**, a novel end-to-end Transformer-based framework for video hashing. BeST introduces a hierarchical structure to learn video representations and binary hash codes while addressing key challenges in video retrieval tasks. 

## Catalogue

- [Getting Started](#getting-started)
- [Data Processing](#data-processing)
- [Project Structure](#Project-Structure)
- [Training Pipeline](#Training-Pipeline)
- [Contact](#Contact)

## Getting Started

1. Clone this repository
2. Create a conda environment and install the dependencies

```
conda env create -f environment.yml
```

## Data Processing

1. Dataset
    BeST is evaluated on the following datasets:
   | Dataset       | Total Videos | Categories                 | Average Keyframes per Video | Keyframe Limit |
   |---------------|--------------|----------------------------|-----------------------------|:--------------:|
   | **ActivityNet** | 14,948       | 200 human activity categories | 14.14                      | 25             |
   | **FCVID**      | 91,016       | 239 categories             | 5.56                       | 10             |

2. Dataset Splitting
   Split the dataset into training, validation, and test sets evenly based on categories. The file IDs for different data splits are stored in `train.txt`, `test.txt`, and `val.txt` files respectively.

   **ActivityNet** contents are as follows, with each line including: videoname, video frame count, category.
   ```
   v_JDg--pjY5gg,3153,10
   v_DFAodsf1dWk,6943,10,10,10
   v_J__1J4MmH4w,3370,10,10,10,10
   ...
   ```

    **FCVID** contents are as follows, with each line including: videoname, category.
   ```
   --0K_j-zexM,76
   --1DKnUmLNQ,163
   --45hTBwKRI,117
   ...
   ```

3. Keyframe Extraction

  For each video:

  - Use **LMSKE** to segment the video into shots and extract keyframes
  - For ActivityNet, limit maximum keyframes to 25 per video
  - For FCVID, limit maximum keyframes to 10 per video
  - For videos with more keyframes than the limit, randomly sample up to the maximum
  - Calculate weights for each keyframe:
    - For each keyframe, calculate its weight as the ratio between the number of all frames in its corresponding shot and the number of keyframes in that shot
    - Example: If a video shot has 100 frames but only 2 extracted keyframes, both keyframes will have a weight of 100/2 = 50
    - These weights are used in the sequentially weighted self-attention mechanism to give appropriate importance to keyframes representing longer shots
<p align="center">
    <img src="./img/video_shot_keyframe.svg" width="80%">
</p>
4. Feature Extraction

   To save time, we provide pre-extracted features for training only the **VTE**.

5. Download Datasets

	Datasets of FCVID and ActivityNet are kindly uploaded by the authors. You can download them from the following links.

    | *Dataset*   | *Link*                                                   |
    | ----------- | ------------------------------------------------------- |
    | FCVID       | [Link](https://pan.baidu.com/s/1sFY6bE1M7xiomOBEWI26og?pwd=mvej) |
    | ActivityNet | [Link](https://pan.baidu.com/s/1sFY6bE1M7xiomOBEWI26og?pwd=mvej) |

2. Data Storage

   Each video has `(n, 768)` image features and `(n, )` weight features.
   ```
    - Store the features of each video in one HDF5 file.
    
    - Store all audio features in another HDF5 file.
    
      The structure of the HDF5 file storing video features is as follows:
      ActivityNet_image.h5
      ├── v_---9CpRcKoU
      │ └── vectors
      │ ├── Shape: (n, 768)
      │ └── Type: float32
      ├── v_--0edUL8zmA
      │ └── vectors
      │ ├── Shape: (n, 768)
      │ └── Type: float32
      ├── v_--1DO2V4K74
      │ └── vectors
      │ ├── Shape: (n, 768)
      │ └── .....
      └── .....
      
      The structure of the HDF5 file storing audio features is as follows:
      ActivityNet_weight.h5
      ├── v_---9CpRcKoU
      │ └── vectors
      │ ├── Shape: (n,)
      │ └── Type: float32
      ├── v_--0edUL8zmA
      │ └── vectors
      │ ├── Shape: (n,)
      │ └── Type: float32
      ├── v_--1DO2V4K74
      │ └── vectors
      │ ├── Shape: (n,)
      │ └── .....
      └── .....
     
      In above structure:
      - Each video's ID serves as the top-level group name.
      - Each group contains a dataset named vectors.
   ```




  ## Project Structure

  This is the overall structure of the project:

```
QuFiH/
│
├── json/               		# Dataset configurations
│   ├── pretrain.json			# configuration for pretrain
│   ├── quantization.json      	# configuration for quantization
│   └── fine_tuning.json      	# configuration for fine_tuning
│
├── loader/            			# Data loading
│   └── dataset_per_label.py	# Load data		
│
├── utils/                      # Utilities
│   ├── loss.py                 # Loss function
│   └── eval.py                 # Metric calculation
│
├── video_llama/                # video_llama Model files
│   ├── common/                
│   ├── configs/       
│   ├── ...       
│   └── models/    
│
├── pre_trained/                # pre-trained models weight
│   ├── BLIP2/                
│   ├── ...       
│   └── ImageBind/   
│
├── pretrain.py       			# pretrian function (stage 1)
├── pretrain_train_hash.py		
├── quantization.py             # quantization function (stage 2)
├── fine_tuning.py           	# fine_tuning function (stage 3, strategy 1)
├── fine_tuning_distillation.py # fine_tuning function (stage 3, strategy 2)
├── fine_tuning_infonce.py      # fine_tuning function (stage 3, strategy 2)
└── README.md          			# Project documentation (this file)
```



## **Training Pipeline**

### **Training**

1. **Prepare the datasets**:

   - Download ActivityNet and FCVID datasets.
   - Preprocess videos into keyframes using **LMSKE**.
   - Configure the dataset paths in the configuration file.

2. **Run Training**:

   ```
   python run.py --config Act_config.json --hashcode_size 64 --batch_size 128 --lr 1e-4
   ```

   **Key Parameters**:

   - `--dataset`: Dataset name (`ActivityNet` or `FCVID`).
   - `--code_length`: Length of the hash code (16, 32, or 64 bits).
   - `--batch_size`: Training batch size (default: 128).
   - `--lr`: Learning rate (default: 1e-4).

 ## Contact

For questions and further information about this research, please don't hesitate to contact us:

| Name         | Email                    |
| ------------ | ------------------------ |
| Yong Chen    | yong.chen@bupt.edu.cn    |
| Yuxiang Zhou | yuxiang.zhou@bupt.edu.cn |

We welcome collaboration opportunities and are happy to provide additional details about our work.
