# Customer Segmentation

An unsupervised machine learning project to segment customers into distinct groups using K-Means clustering and PCA.

## Overview

This project applies clustering algorithms to customer data to identify meaningful segments for business insights, supported by a full visual dashboard.

## Project Structure

```
├── preprocess.py            # Data loading, cleaning & scaling
├── cluster_model.py         # K-Means clustering, PCA & visualization
├── customer_data.csv        # Customer dataset
├── eda_plots.png            # Exploratory data analysis
├── elbow_silhouette.png     # Elbow method & silhouette score plots
├── cluster_dashboard.png    # Full cluster visualization dashboard
└── radar_chart.png          # Cluster profile radar chart
```

## Features

- Data preprocessing and feature scaling
- Optimal cluster selection via Elbow Method & Silhouette Score
- K-Means clustering with PCA dimensionality reduction
- Rich visualizations: cluster dashboard, radar chart, EDA

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python preprocess.py
python cluster_model.py
```

## Results

Cluster visualizations and dashboards are saved as PNG files.

---
*Internship Project — Data Science Track*
