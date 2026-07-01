# EV Energy Demand Prediction & Conservation (EMD-SOA-CNN)

This repository contains the implementation of the **EV Energy Demand Prediction & Conservation** project, featuring empirical mode decomposition (EMD) and a Convolutional Neural Network (CNN) optimized via the Seagull Optimization Algorithm (SOA).

## Project Overview

Accurate prediction of Electric Vehicle (EV) energy demand is critical for optimizing charging stations and managing smart grids. This project simulates EV driving scenarios and wireless communication (CRN) features, decomposes the energy consumption time-series using Empirical Mode Decomposition (EMD), and trains a hybrid EMD-CNN-SOA model to achieve high-accuracy prediction.

### Key Features
* **Empirical Mode Decomposition (EMD):** Decomposes complex EV energy demand data into Intrinsic Mode Functions (IMFs) to capture localized time-series patterns.
* **Hybrid CNN Architecture:** Extracts spatial-temporal features from the decomposed channels.
* **Seagull Optimization Algorithm (SOA):** Automatically optimizes the final layer weights of the EMD-CNN model to minimize prediction error.
* **Comparative Baselines:** Includes implementations of RNN, LSTM, and Deep-CNN for performance benchmarking.

---

## Getting Started

### Prerequisites
* Python 3.8+ (tested on Python 3.14.5)
* Virtual environment support

### Running the Pipeline
You can run the entire pipeline (virtual environment creation, dependency installation, simulation, training, evaluation, and visualization) using the provided bash script:

```bash
chmod +x run.sh
./run.sh
```

---

## Experimental Results

Below are the comparative metrics obtained on the simulated EV Energy Demand test set:

| Algorithm | MAE | MSE | RMSE | Accuracy (%) |
| :--- | :--- | :--- | :--- | :--- |
| **EMD-CNN-SOA (Proposed)** | **8.4588** | **116.0246** | **10.7715** | **83.43%** |
| LSTM | 10.9697 | 196.8539 | 14.0305 | 73.75% |
| RNN | 11.0480 | 199.4099 | 14.1213 | 73.41% |
| Deep-CNN | 11.1435 | 203.4168 | 14.2624 | 73.21% |

All predictions, model weights, and evaluation metrics are saved under `data/`, and generated comparative plots are located under `plots/`.
