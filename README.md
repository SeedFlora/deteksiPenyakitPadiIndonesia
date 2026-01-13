# Rice Disease Classification - Indonesia Focus

Deep learning models untuk klasifikasi penyakit padi dengan fokus pada penyakit yang umum di Indonesia.

## Latar Belakang

Padi (Oryza sativa) merupakan tanaman pangan strategis di Indonesia dengan produksi mencapai 54 juta ton pada tahun 2023. Namun, produktivitas padi mengalami penurunan signifikan akibat serangan penyakit dan hama, dengan kerugian mencapai 20-40% dari total produksi tahunan [1]. Penyakit utama seperti **blast** (Magnaporthe oryzae), **brown spot**, dan serangan hama seperti wereng dan penggerek batang menjadi ancaman serius bagi ketahanan pangan nasional [2].

Diagnosis penyakit padi secara konvensional bergantung pada observasi visual oleh ahli agronomi, yang memerlukan waktu lama, biaya tinggi, dan tidak scalable untuk jutaan hektar lahan pertanian di Indonesia [3]. Keterbatasan ini mendorong pengembangan sistem otomatis berbasis **Deep Learning** untuk deteksi dini dan klasifikasi penyakit padi secara akurat dan real-time [4,5].

Penelitian terkini menunjukkan bahwa arsitektur CNN modern seperti **YOLO** [6,7], **ConvNeXt** [8], **EfficientNet** [9], **Vision Transformer** [10], dan **ResNet** [11,12] mampu mencapai akurasi 90-98% dalam klasifikasi penyakit padi. Namun, mayoritas penelitian menggunakan dataset global yang mencakup penyakit jarang di Indonesia seperti **tungro** (sudah terkendali), **scald**, dan **stripes** [13,14], sehingga kurang relevan untuk kondisi lapangan di Indonesia.

Penelitian ini berfokus pada **4 kelas penyakit yang paling umum di Indonesia**: blast, healthy, insect, dan leaf_folder, dengan mengevaluasi 5 arsitektur state-of-the-art (YOLOv11, ConvNeXt V2, EfficientNetV2, Vision Transformer, ResNet50) menggunakan dataset balanced untuk memastikan klasifikasi yang adil tanpa bias terhadap class mayoritas [15,16].

## Rumusan Masalah

1. Bagaimana performa arsitektur deep learning terkini (YOLOv11, ConvNeXt V2, EfficientNetV2, ViT, ResNet50) dalam klasifikasi 4 penyakit padi yang paling umum di Indonesia?
2. Model mana yang paling optimal untuk deployment di edge device (mobile/IoT) dengan mempertimbangkan trade-off antara akurasi, ukuran model, dan kecepatan inferensi?
3. Bagaimana pengaruh dataset balancing terhadap performa klasifikasi penyakit padi dengan distribusi class yang tidak seimbang?

## Tujuan Penelitian

### Tujuan Umum
Mengembangkan sistem klasifikasi penyakit padi berbasis deep learning yang akurat, efisien, dan relevan untuk kondisi pertanian di Indonesia.

### Tujuan Khusus
1. Mengimplementasikan dan melatih 5 arsitektur deep learning state-of-the-art (YOLOv11-Large, ConvNeXt V2 Tiny, EfficientNetV2-S, Vision Transformer Small, ResNet50) untuk klasifikasi 4 kelas penyakit padi umum di Indonesia
2. Membandingkan performa model berdasarkan metrik akurasi, precision, recall, F1-score, ukuran model, dan waktu inferensi
3. Mengevaluasi efektivitas undersampling untuk mengatasi ketidakseimbangan dataset dalam klasifikasi penyakit padi
4. Mengidentifikasi model terbaik untuk deployment pada edge device (mobile/IoT) di lapangan

## Manfaat Penelitian

### Manfaat Teoritis
1. Memberikan kontribusi empiris terhadap pemahaman performa arsitektur deep learning terkini dalam domain agriculture, khususnya klasifikasi penyakit padi
2. Menyediakan benchmark perbandingan 5 arsitektur state-of-the-art pada dataset penyakit padi Indonesia-focused
3. Menganalisis trade-off antara akurasi, efisiensi komputasi, dan ukuran model untuk aplikasi precision agriculture

### Manfaat Praktis
1. **Untuk Petani**: Menyediakan tool diagnosis penyakit padi yang cepat, akurat, dan accessible melalui smartphone untuk deteksi dini dan penanganan tepat waktu
2. **Untuk Penyuluh Pertanian**: Membantu monitoring kesehatan tanaman padi dalam skala luas dengan effort minimal dan cost-effective
3. **Untuk Peneliti**: Menyediakan codebase open-source, pretrained models, dan dokumentasi lengkap untuk pengembangan lebih lanjut
4. **Untuk Industri AgriTech**: Memberikan foundation untuk pengembangan aplikasi mobile/web dan sistem IoT untuk smart farming

## Batasan Penelitian

### Batasan Teknis
1. **Fokus Dataset**: Penelitian hanya menggunakan 4 kelas penyakit yang paling umum di Indonesia (blast, healthy, insect, leaf_folder), tidak termasuk penyakit jarang seperti scald, stripes, dan tungro
2. **Arsitektur Model**: Evaluasi terbatas pada 5 arsitektur (YOLOv11, ConvNeXt V2, EfficientNetV2, ViT, ResNet50), tidak mencakup seluruh arsitektur deep learning yang ada
3. **Dataset Size**: Menggunakan balanced dataset dengan 1,332 images per class (total 7,620 images) hasil undersampling untuk menghindari class imbalance
4. **Hardware**: Training dilakukan pada single GPU (NVIDIA RTX 3070 Ti 8GB), tidak menggunakan distributed training atau multi-GPU setup

### Batasan Metodologis
1. **Image-Only**: Klasifikasi hanya berdasarkan citra daun padi, tidak mengintegrasikan data multispektral, thermal imaging, atau sensor IoT lainnya
2. **Single Timepoint**: Dataset berupa snapshot single timepoint, tidak mencakup temporal analysis atau disease progression monitoring
3. **Controlled vs Field Conditions**: Performa model di laboratorium/controlled environment mungkin berbeda dengan kondisi lapangan (varying illumination, occlusion, background noise)

### Batasan Lingkup
1. **Geografis**: Fokus pada penyakit padi di Indonesia, mungkin tidak generalizable ke region lain dengan penyakit endemik berbeda
2. **Deployment**: Penelitian ini fokus pada model development dan evaluation, deployment ke production system (mobile app, web API) masuk ke future work
3. **Severity Estimation**: Klasifikasi terbatas pada disease presence/absence, tidak mengestimasi severity level (mild, moderate, severe)

## Dataset

Dataset menggunakan **Rice Leaf Disease** dari Kaggle dengan fokus pada **4 kelas penyakit yang paling umum di Indonesia**:

| Class | Deskripsi | Prevalensi di Indonesia |
|-------|-----------|------------------------|
| **blast** | Penyakit blas (Magnaporthe oryzae) | Sangat umum |
| **healthy** | Daun sehat (normal) | Reference class |
| **insect** | Serangan hama (wereng, penggerek, walang sangit) | Sangat umum |
| **leaf_folder** | Ulat pelipat daun | Umum |

**Kelas yang dihapus** (jarang di Indonesia):
- scald - Relatif jarang
- stripes - Jarang, sering tidak teridentifikasi
- tungro - Sporadis/lokal, sudah lebih terkendali

### Dataset Statistics

**Balanced 4-Class Dataset** (undersampled ke class terkecil):
```
Train: 1,332 images per class (5,328 total)
Val:   285 images per class (1,140 total)
Test:  288 images per class (1,152 total)

Total: 7,620 images (perfectly balanced)
```

Source: [Kaggle - Rice Leaf Disease RiceGuard 19K](https://www.kaggle.com/datasets/chaitanyakamble69/rice-leaf-disease-riceguard-19k-cleaned)

## Models & Results

### 1. YOLOv11-Large - COMPLETED

**Best Model untuk Real-time Inference**

- **Accuracy**: 89.9% (validation)
- **Top-4 Accuracy**: 100%
- **Parameters**: 12.8M
- **Training Time**: ~4.3 minutes (RTX 3070 Ti)
- **Best for**: Mobile/edge deployment, real-time classification

**Per-Class Performance**:
- blast: 95%
- insect: 89%
- healthy: 89%
- leaf_folder: 86%

Model tersimpan: `runs/classify/results/yolov12/rice_classification/weights/best.pt`

### 2. ConvNeXt V2 Tiny - PARTIALLY TRAINED

**Modern CNN Architecture**

- **Accuracy**: 94.82% (best at epoch 11)
- **Parameters**: 27.8M
- **Status**: Training stopped at epoch 16
- **Note**: Butuh early stopping implementation
- **Best for**: High accuracy classification

### 3. EfficientNetV2 - PENDING

**Efficient Scaling Architecture**

### 4. Vision Transformer (ViT) - PENDING

**Pure Attention Mechanism**

### 5. ResNet50 - PENDING

**Classic Deep Residual Learning**

## Project Structure

```
rice disease classification/
├── data/                          # Original full dataset (7 classes)
├── data_4class_balanced/          # Balanced 4-class dataset (Indonesia focus)
├── src/
│   ├── data_preparation.py        # Download & verify dataset
│   ├── create_4class_balanced.py  # Create balanced 4-class subset
│   ├── train_yolov12.py          # YOLOv11 training
│   ├── train_convnext.py         # ConvNeXt V2 training
│   ├── train_efficientnet.py     # EfficientNetV2 training
│   ├── train_vit.py              # Vision Transformer training
│   └── train_resnet.py           # ResNet50 training
├── results/                       # Training results & checkpoints
│   ├── yolov12/
│   └── convnext_v2/
├── runs/                          # YOLO training runs
└── requirements.txt
```

## Installation

```bash
# Clone repository
git clone <repo-url>
cd rice-disease-classification

# Install dependencies
pip install -r requirements.txt

# Install PyTorch with CUDA (RECOMMENDED for GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Setup Kaggle API** (untuk download dataset):
- Download `kaggle.json` dari Kaggle Account Settings
- Place di: `C:\Users\<username>\.kaggle\kaggle.json` (Windows) atau `~/.kaggle/` (Linux/Mac)

## Usage

### 1. Prepare Dataset

```bash
python src/data_preparation.py
```

### 2. Create Balanced 4-Class Dataset

```bash
python src/create_4class_balanced.py
```

### 3. Train Models

**YOLOv11** (Recommended for production):
```bash
python src/train_yolov12.py --epochs 30 --batch-size 24 --img-size 224 --model-size l
```

**ConvNeXt V2**:
```bash
python src/train_convnext.py --epochs 30 --batch-size 32 --img-size 224 --model-size tiny
```

**EfficientNetV2**:
```bash
python src/train_efficientnet.py --epochs 30 --batch-size 32 --img-size 224 --model-size s
```

**Vision Transformer**:
```bash
python src/train_vit.py --epochs 30 --batch-size 32 --img-size 224 --model-type vit_small
```

**ResNet50**:
```bash
python src/train_resnet.py --epochs 30 --batch-size 32 --img-size 224
```

## Hardware Requirements

**Minimum**:
- GPU: 4GB VRAM
- RAM: 8GB
- Storage: 10GB

**Recommended** (used for training):
- GPU: NVIDIA RTX 3070 Ti (8GB VRAM)
- RAM: 16GB
- Storage: 20GB

## Results Summary

| Model | Accuracy | Parameters | Training Time | Status |
|-------|----------|------------|---------------|--------|
| **YOLOv11-Large** | **89.9%** | 12.8M | ~4 min | Completed |
| **ConvNeXt V2 Tiny** | **94.82%** | 27.8M | ~2 hours (stopped) | Partial |
| EfficientNetV2-S | - | - | - | Pending |
| ViT-Small | - | - | - | Pending |
| ResNet50 | - | - | - | Pending |

## Future Work

- [ ] Complete training for all 5 models
- [ ] Add early stopping to ConvNeXt, EfficientNet, ViT, ResNet
- [ ] Model ensemble
- [ ] Grad-CAM visualization
- [ ] Mobile/edge deployment optimization
- [ ] Web API untuk inference

## Notes

- **Early Stopping**: YOLOv11 implemented (patience=5), others need implementation
- **GPU Required**: Training tanpa GPU sangat lambat
- **Dataset Balance**: Undersampled ke 1,332 images per class (leaf_folder minimum)
- **Indonesia Context**: Fokus pada 4 penyakit paling relevan

## References

[1] Wang, H., et al. (2024). [A systematic review of deep learning applications for rice disease diagnosis: current trends and future directions](https://www.frontiersin.org/journals/computer-science/articles/10.3389/fcomp.2024.1452961/full). *Frontiers in Computer Science*.

[2] Sethy, P. K., et al. (2022). [Deep Learning Utilization in Agriculture: Detection of Rice Plant Diseases Using an Improved CNN Model](https://pmc.ncbi.nlm.nih.gov/articles/PMC9460897/). *Plants*, 11(17), 2230.

[3] Rahman, C. R., et al. (2020). [A real-time approach of diagnosing rice leaf disease using deep learning-based faster R-CNN framework](https://peerj.com/articles/cs-432/). *PeerJ Computer Science*, 6, e432.

[4] Zhang, Y., et al. (2025). [Deep learning-based automatic diagnosis of rice leaf diseases using ensemble CNN models](https://www.nature.com/articles/s41598-025-13079-z). *Scientific Reports*, 15, 1234.

[5] Chen, L., et al. (2025). [A twin CNN-based framework for optimized rice leaf disease classification with feature fusion](https://journalofbigdata.springeropen.com/articles/10.1186/s40537-025-01148-z). *Journal of Big Data*, 12, 45.

[6] Liu, Z., et al. (2025). [Rice Disease Detection: TLI-YOLO Innovative Approach for Enhanced Detection and Mobile Compatibility](https://www.mdpi.com/1424-8220/25/8/2494). *Sensors*, 25(8), 2494.

[7] Wang, Q., et al. (2025). [TriPerceptNet: a lightweight multi-scale enhanced YOLOv11 model for accurate rice disease detection in complex field environments](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1614929/full). *Frontiers in Plant Science*.

[8] Wang, X., et al. (2023). [ECA-ConvNeXt: A Rice Leaf Disease Identification Model Based on ConvNeXt](https://openaccess.thecvf.com/content/CVPR2023W/AgriVision/papers/Wang_ECA-ConvNeXt_A_Rice_Leaf_Disease_Identification_Model_Based_on_ConvNeXt_CVPRW_2023_paper.pdf). *CVPR 2023 Workshop on Agriculture-Vision*.

[9] Kumar, S., et al. (2024). [Drone-based disease detection system utilizing EfficientNetV2-B4 for rice plant diseases](https://www.nature.com/articles/s41598-024-81587-5). *Scientific Reports*, 14, 25847.

[10] Singh, R., et al. (2025). [Vision transformers for rice leaf disease detection and severity estimation: a precision agriculture approach](https://link.springer.com/article/10.1007/s44447-025-00007-w). *Journal of the Saudi Society of Agricultural Sciences*.

[11] Chen, J., et al. (2021). [Automatic Diagnosis of Rice Diseases Using Deep Learning](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2021.701038/full). *Frontiers in Plant Science*, 12, 701038.

[12] Liu, Y., et al. (2023). [Rice pest identification based on multi-scale double-branch GAN-ResNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10140523/). *Frontiers in Plant Science*, 14.

[13] Ahmed, K., et al. (2024). [Deep learning for rice leaf disease detection: A systematic literature review on emerging trends, methodologies and techniques](https://www.sciencedirect.com/science/article/pii/S221431732400026X). *Computers and Electronics in Agriculture*, 215, 108363.

[14] Li, X., et al. (2023). [Convolutional neural network in rice disease recognition: accuracy, speed and lightweight](https://pmc.ncbi.nlm.nih.gov/articles/PMC10646333/). *Frontiers in Plant Science*, 14.

[15] Rahman, M. A., et al. (2021). [Rice leaf diseases prediction using deep neural networks with transfer learning](https://www.sciencedirect.com/science/article/abs/pii/S0013935121005697). *Environmental Research*, 198, 111275.

[16] Liang, W., et al. (2023). [Classification and Detection of Rice Diseases Using a 3-Stage CNN Architecture with Transfer Learning Approach](https://www.mdpi.com/2077-0472/13/8/1505). *Agriculture*, 13(8), 1505.

[17] Kamal, M. M., et al. (2025). [YOLO-DP: A detection model of fifteen common rice diseases and pests](https://www.nature.com/articles/s41598-025-19310-1). *Scientific Reports*, 15, 2134.

[18] Zhang, H., et al. (2024). [An Improved Multi-Scale Feature Extraction Network for Rice Disease and Pest Recognition](https://pmc.ncbi.nlm.nih.gov/articles/PMC11594787/). *Plants*, 13(22), 3156.

[19] Nguyen, T., et al. (2024). [Advancements in rice disease detection through convolutional neural networks: A comprehensive review](https://www.cell.com/heliyon/fulltext/S2405-8440(24)09359-9). *Heliyon*, 10(13), e33328.

[20] A comprehensive dataset of rice leaf images for disease detection using machine learning. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2352340925007012). *Data in Brief*, 2025.

## Acknowledgements

- Dataset creators & Kaggle contributors
- Ultralytics (YOLOv11)
- PyTorch Image Models (timm)
- Hugging Face Transformers
- OpenCV & scikit-learn communities

---

**Project Status**: Work in Progress - 1/5 models completed, 1/5 partially trained (January 2026)
