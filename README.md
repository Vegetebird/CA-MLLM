<h1 align="center"> <a href="https://arxiv.org/pdf/2603.06704">📷 On the Generalization Capacities of MLLMs for <br> Spatial Intelligence [ICLR 2026 Oral]</a></h1>

<p align="center">
  <img src="assets/moti.png" width="100%">
</p>

This is the official implementation of the approach described in the paper of 📷 CA-MLLM:

> [**📷 On the Generalization Capacities of MLLMs for Spatial Intelligence**](https://arxiv.org/pdf/2603.06704),            
> Gongjie Zhang, Wenhao Li, Quanhao Qian, Jiuniu Wang, Deli Zhao, Shijian Lu, Ran Xu             
> *In International Conference on Learning Representations (ICLR), 2026*

## 😮 Highlights

### 🚀 Camera-Awareness for Generalizable Spatial Intelligence

- 🔥 **Core Insight**: We identify that "RGB-only" MLLMs suffer from **geometric ambiguity**, leading to poor cross-camera generalization. **CA-MLLM** solves this by:
  i) **Dense Camera Ray Embedding**: Explicitly injecting camera ray direction into visual tokens.
  ii) **Geometric Augmentation**: Decoupling scene content from camera geometry via intrinsic-aware transformations.
  iii) **Prior Distillation**: Distilling geometric priors from 3D foundation models to handle "in-the-wild" images.

<p align="center"><img src="assets/arch.png" width="55%" alt="" /></p>

### 🏆 Superior Cross-Camera Generalization

- 🔥 **SOTA Capabilities & Robustness**: CA-MLLM achieves state-of-the-art performance on **SPAR-Bench**, **VSI-Bench**, **CV-Bench-3D**, and **BLINK-Spatial**. Extensive experiments demonstrate that our framework effectively disentangles camera parameters from object properties, enabling robust spatial reasoning across diverse camera configurations.

<p align="center"><img src="assets/results.png" width="100%" alt="" /></p>

## 🛠️ Installation

You can easily set up the environment:

```bash
conda create -n camllm python=3.10 -y
conda activate camllm
conda install pytorch==2.5.0 torchvision==0.20.0 torchaudio==2.5.0 pytorch-cuda=12.4 "mkl<2024.1" -c pytorch -c nvidia -y
pip3 install -r requirements.txt
pip3 install "git+https://ghfast.top/github.com/facebookresearch/pytorch3d.git" --no-build-isolation
pip install flash-attn==2.5.8 --no-build-isolation --no-cache-dir
pip3 install -e .
```

## 📂 Data Preparation

Please refer to [DATASETS.md](DATASETS.md) for detailed instructions on dataset preparation. 

## ⚡ Evaluation

We evaluate our model on the following datasets:

- **Spatial Grounding**: ScanRefer (Original and Resized), ScanNet (Single-frame, 4-Frames, and Resized)
- **Spatial Reasoning**: SPAR-Bench, VSI-Bench, CV-Bench-3D, BLINK-Spatial

To evaluate the model on standard benchmarks, including Spatial Grounding and Spatial Reasoning:

  ```bash
  ## Spatial Grounding
  bash scripts/evaluation/eval_sg.sh

  ## Spatial Reasoning
  bash scripts/evaluation/eval_sr.sh
  ```
> [!TIP]
> Evaluation scripts contain multiple benchmarks (e.g., robustness tests). Please uncomment them as needed.

## 🚀 Training

We provide scripts for training on Spatial Grounding and Spatial Reasoning:

  ```bash
  ## Spatial Grounding
  bash scripts/train/train_sg.sh

  ## Spatial Reasoning
  bash scripts/train/train_sr.sh
  ```

## 🖊️ Citation

If you find this project useful, please cite our paper:

```bibtex
@inproceedings{camllm2026,
  title={On the Generalization Capacities of MLLMs for Spatial Intelligence},
  author={Gongjie Zhang, Wenhao Li, Quanhao Qian, Jiuniu Wang, Deli Zhao, Shijian Lu, Ran Xu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

## 🙏 Acknowledgements

We thank the open-source community for their contributions. This project is built upon [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL) and [UniDepth](https://github.com/lpiccinelli-eth/UniDepth). We also thank [VG-LLM](https://github.com/LaVi-Lab/VG-LLM) for releasing the codes.


## 🔒 Licence

This project is licensed under the terms of the MIT license.