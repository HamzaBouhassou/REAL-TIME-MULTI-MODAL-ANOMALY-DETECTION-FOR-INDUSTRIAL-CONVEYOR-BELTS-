# Real-Time Multi-Modal Anomaly Detection for Industrial Conveyor Belts

## Master's Thesis

**Author:** Hamza Bouhassou
**University:** Istanbul Aydin University
**Institute:** Institute of Graduate Studies
**Degree:** Master's Thesis

---

## Overview

This repository contains the implementation developed for my master's thesis entitled **"Real-Time Multi-Modal Anomaly Detection for Industrial Conveyor Belts."**

The proposed framework introduces a real-time Cyber-Physical System (CPS) for intelligent conveyor belt monitoring by combining multiple artificial intelligence techniques into a unified detection architecture. Unlike conventional single-model approaches, the system integrates supervised object detection, unsupervised anomaly detection, motion analysis, and vision-language reasoning to improve detection accuracy while reducing false alarms.

The framework is designed for deployment in industrial environments such as cement plants, mining operations, and manufacturing facilities where uninterrupted conveyor belt operation is critical.

---

## Research Objectives

The main objectives of this research are:

* Develop a real-time multi-modal anomaly detection framework.
* Detect conveyor belt defects and abnormal operating conditions.
* Improve small-object detection using Wavelet Transform Convolution (WTConv).
* Introduce a Scale-Based Dynamic Loss (SD Loss) for better localization of small defects.
* Detect previously unseen anomalies using a Convolutional Variational Autoencoder (Conv-VAE).
* Generate human-readable diagnostic reports using BLIP-2.
* Fuse multiple AI models into a single decision engine for reliable industrial monitoring.

---

## System Architecture

The proposed framework consists of four independent detection pillars:

### 1. Kinematic Detection

* Farneback Dense Optical Flow
* Conveyor belt JAM detection
* Real-time motion analysis

### 2. Supervised Detection

* YOLOv11s
* Wavelet Transform Convolution (WTConv)
* Scale-Based Dynamic Loss (SD Loss)

Detects conveyor belt defects including:

* Belt tears
* Material accumulation
* Material spillage
* Surface damage

### 3. Unsupervised Anomaly Detection

* Convolutional Variational Autoencoder (Conv-VAE)

Detects previously unseen anomalies using:

* Reconstruction Error
* Latent Covariance Shift

### 4. Semantic Explanation

* BLIP-2 Vision-Language Model

Generates natural-language explanations of detected anomalies for plant operators.

---

## Fusion Decision Engine

The outputs of all four detection pillars are combined by a Fusion Decision Engine that validates alerts before notifying operators.

This multi-modal strategy significantly reduces false positives while maintaining real-time performance.

---

## Technologies Used

* Python
* PyTorch
* Ultralytics YOLOv11
* OpenCV
* FastAPI
* BLIP-2
* Conv-VAE
* WTConv
* SQLite
* ThreadPoolExecutor
* NumPy

---

## Dataset

The system was trained and evaluated using real industrial conveyor belt footage collected from a Moroccan cement plant.

The dataset contains multiple conveyor belt defect categories, including:

* Belt tears
* Material accumulation
* Material spillage
* Conveyor surface damage

The industrial dataset includes challenging real-world conditions such as:

* Dust
* Camera vibration
* Variable lighting
* Multiple simultaneous defects

---

## Key Contributions

* Multi-modal anomaly detection framework
* Real-time Cyber-Physical System architecture
* WTConv integration into YOLOv11s
* Novel Scale-Based Dynamic Loss
* Conv-VAE latent anomaly detection
* BLIP-2 semantic diagnostics
* Fusion Decision Engine for intelligent alert validation

---

## Repository Structure

```text
├── datasets/
├── models/
├── training/
├── inference/
├── backend/
├── utils/
├── notebooks/
├── results/
├── thesis.pdf
└── README.md
```

---

## Performance

The proposed framework achieves:

* Real-time processing (>30 FPS)
* Accurate multi-class defect detection
* Detection of unknown anomalies
* Explainable AI-based diagnostic reporting
* Reduced false alarm rate through multi-modal fusion

---

## Thesis

This repository accompanies the Master's Thesis:

**Real-Time Multi-Modal Anomaly Detection for Industrial Conveyor Belts**

submitted to the **Institute of Graduate Studies, Istanbul Aydin University**.

---

## Citation

If you use this work for research purposes, please cite:

> Hamza Bouhassou, *Real-Time Multi-Modal Anomaly Detection for Industrial Conveyor Belts*, Master's Thesis, Istanbul Aydin University.

---

## License

This repository is intended for academic and research purposes.
