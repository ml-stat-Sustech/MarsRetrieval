#  MarsRetrieval: Benchmarking Vision-Language Models for Planetary-Scale Geospatial Retrieval on Mars


<p align="center">
  <a href="https://arxiv.org/abs/2602.13961">📘 Paper</a>  |
  <a href="https://huggingface.co/collections/SUSTech/marsretrieval">🤗 Datasets</a>

</p>


<p align="center">
  Shuoyuan Wang<sup>1</sup>, Yiran Wang<sup>2</sup>, Hongxin Wei<sup>1*</sup>
</p>

<p align="center">
  <sup>1</sup>Department of Statistics and Data Science, Southern University of Science and Technology, Shenzhen, China<br/>
  <sup>2</sup>Department of Earth and Space Sciences, Southern University of Science and Technology, Shenzhen, China<br/>
  <sup>*</sup>Corresponding author
</p>

## Overview
We introduce MarsRetrieval, an extensive retrieval benchmark for evaluating the utility of vision-language models in Martian geospatial discovery. Specifically, MarsRetrieval organizes evaluation into 3 complementary tasks: (1) paired image–text retrieval, (2) landform retrieval and (3) global geo-localization, covering multiple spatial scales and diverse geomorphic origins. MarsRetrieval aims to bridge the gap between multimodal AI capabilities and the needs of real-world planetary research.


<p align="center">
  <img src="docs/assets/teaser.png" width="800">
  <br>
</p>


## Setup

**1. Installation**

For installation and other package requirements, please follow the instructions detailed in [docs/INSTALL.md](docs/INSTALL.md).

**2. Data preparation**

Please follow the instructions at [docs/DATASET.md](docs/DATASET.md) to prepare all datasets.

## Quick Start

Example runs by task (e.g., [PE-Core](https://arxiv.org/abs/2504.13181), [Qwen3-VL-Embedding](https://arxiv.org/abs/2601.04720), [MarScope](https://arxiv.org/abs/2601.15949)):

**Paired Image-Text Retrieval**
```bash
GPU_ID=0
bash scripts/paired_image_text_retrieval/openclip.sh ${GPU_ID}
bash scripts/paired_image_text_retrieval/qwen3_vl_embedding.sh ${GPU_ID}
bash scripts/paired_image_text_retrieval/marscope.sh ${GPU_ID}
```

**Landform Retrieval**
```bash
GPU_ID=0
bash scripts/landform_retrieval/openclip.sh ${GPU_ID}
bash scripts/landform_retrieval/qwen3_vl_embedding.sh ${GPU_ID}
bash scripts/landform_retrieval/marscope.sh ${GPU_ID}
```

**Global Geo-Localization**

We highly recommend building the database in distributed mode first, then you can run experiments on a single GPU.
```bash
# Distributed DB build with 8 GPUs
bash scripts/geolocalization/openclip.sh 0,1,2,3,4,5,6,7

# Single-GPU runs
GPU_ID=0
bash scripts/geolocalization/openclip.sh ${GPU_ID}
bash scripts/geolocalization/qwen3_vl_embedding.sh ${GPU_ID}
bash scripts/geolocalization/marscope.sh ${GPU_ID}
```

For more models, see the scripts under [scripts/paired_image_text_retrieval](scripts/paired_image_text_retrieval), [scripts/landform_retrieval](scripts/landform_retrieval), and [scripts/geolocalization](scripts/geolocalization), or run [scripts/eval_embedding.sh](scripts/eval_embedding.sh) with model configs in [configs/model/model_factory.py](configs/model/model_factory.py).

## Supported Models

| Category | Model |
| --- | --- |
| **Encoder-based** | [DFN2B-CLIP-ViT-L-14](https://arxiv.org/abs/2309.17425) |
| | [ViT-L-16-SigLIP-384](https://arxiv.org/abs/2303.15343) |
| | [ViT-L-16-SigLIP2-512](https://arxiv.org/abs/2502.14786) |
| | [PE-Core-L-14-336](https://arxiv.org/abs/2504.13181) |
| | [BGE-VL-large](https://arxiv.org/abs/2412.14475) |
| | [AIMv2 (224 / 448)](https://machinelearning.apple.com/research/multimodal-autoregressive) |
| | [DINOv3-ViT-L/16](https://arxiv.org/abs/2508.10104) |
| | [MarScope](https://arxiv.org/abs/2601.15949) |
| **MLLM-based** | [E5-V](https://arxiv.org/abs/2407.12580) |
| | [GME](https://arxiv.org/abs/2412.16855) |
| | [B3++](https://arxiv.org/abs/2505.11293) |
| | [jina-embeddings-v4](https://arxiv.org/abs/2506.18902) |
| | [VLM2Vec-V2.0](https://arxiv.org/abs/2507.04590) |
| | [Ops-MM-embedding-v1](https://huggingface.co/OpenSearch-AI/Ops-MM-embedding-v1-2B) |
| | [Qwen3-VL-Embedding](https://arxiv.org/abs/2601.04720) |
| | [UEmbed](https://arxiv.org/abs/2608.02583) |
| | [WeMM-Embedding](https://arxiv.org/abs/2608.24053) |
| | [Ovis-VL-Embedding](https://arxiv.org/abs/2609.25165) |
| | [EmbeddingGemma-2](https://huggingface.co/google/embeddinggemma-2) |
| | Seed1.6-Embedding-1215 |

## Citation

If you find this useful in your research, please consider citing:
```
@article{wang2026marsretrieval,
  title={MarsRetrieval: Benchmarking Vision-Language Models for Planetary-Scale Geospatial Retrieval on Mars},
  author={Wang, Shuoyuan and Wang, Yiran and Wei, Hongxin},
  journal={arXiv preprint arXiv:2602.13961},
  year = {2026}
}
```
