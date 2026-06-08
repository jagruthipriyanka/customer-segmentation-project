# 🎯 Customer Segmentation Dashboard

[![GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-blue?style=for-the-badge&logo=github)](https://jagruthipriyanka.github.io/customer-segmentation-project/)
[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

> **Unsupervised ML-powered customer segmentation** using K-Means Clustering, PCA dimensionality reduction, and an interactive web dashboard for exploring segment insights.

---

## 🖥️ Live Demo

**👉 [View Interactive Dashboard](https://jagruthipriyanka.github.io/customer-segmentation-project/)**

The dashboard features a premium dark theme with interactive Chart.js visualizations, searchable data tables, and detailed segment profiles.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🤖 **K-Means Clustering** | Automatic customer segmentation with optimal K selection |
| 📊 **PCA Visualization** | 2D & 3D dimensionality reduction for cluster visualization |
| 📈 **Elbow & Silhouette Analysis** | Data-driven approach to determine optimal cluster count |
| 🎯 **Segment Profiling** | Detailed characteristics and business strategies per segment |
| 🌐 **Interactive Dashboard** | Real-time explorable web dashboard with Chart.js |
| 📋 **Data Explorer** | Searchable, filterable customer data table |
| 🎨 **Rich Visualizations** | Radar charts, bubble charts, heatmaps, and more |

---

## 📸 Dashboard Preview

The interactive dashboard includes:
- **KPI Cards** — Total customers, avg income, revenue, silhouette score
- **Elbow & PCA Charts** — Optimal K selection + 2D cluster scatter plot
- **Segment Profile Cards** — Stats & business strategy for each segment
- **Radar Chart** — Feature comparison across all 4 segments
- **Bubble Chart** — Spending vs purchase frequency visualization
- **Category Analysis** — Product preference breakdown by segment
- **Revenue Distribution** — Revenue contribution per segment
- **Data Explorer** — Searchable, filterable customer table with segment tags

---

## 🛠️ Tech Stack

- **Python 3.8+** — Core analysis engine
- **scikit-learn** — K-Means clustering, PCA, StandardScaler
- **pandas & numpy** — Data manipulation and analysis
- **matplotlib & seaborn** — Static visualizations
- **Chart.js** — Interactive web-based charts
- **HTML/CSS/JS** — Dashboard frontend with glassmorphism dark theme

---

## 📁 Project Structure

```
customer-segmentation-project/
├── index.html                      # 🌐 Interactive web dashboard
├── README.md
├── requirements.txt
├── customer_segmentation.py        # 🤖 Main ML analysis script
├── generate_data.py                # 📦 Synthetic dataset generator
├── data/
│   ├── customers.csv               # Raw customer dataset
│   └── customers_segmented.csv     # Segmented results with labels
└── outputs/
    ├── elbow_method.png            # Elbow curve for optimal K
    ├── silhouette_scores.png       # Silhouette score analysis
    ├── cluster_2d_pca.png          # 2D PCA cluster visualization
    ├── cluster_3d_pca.png          # 3D PCA cluster visualization
    ├── segment_profiles.png        # Segment radar chart
    ├── feature_distributions.png   # Feature distributions by segment
    ├── correlation_heatmap.png     # Feature correlation matrix
    ├── segment_summary.png         # Segment statistics table
    ├── category_analysis.png       # Product category analysis
    └── pair_plot.png               # Pairwise feature scatter plots
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation & Run

```bash
# Clone the repository
git clone https://github.com/jagruthipriyanka/customer-segmentation-project.git
cd customer-segmentation-project

# Install dependencies
pip install -r requirements.txt

# Generate customer data
python generate_data.py

# Run segmentation analysis
python customer_segmentation.py
```

### View Dashboard Locally

```bash
# Start a local server
python -m http.server 8080

# Open http://localhost:8080 in your browser
```

---

## 📊 Dataset Description

| Feature | Description | Range |
|---------|-------------|-------|
| `CustomerID` | Unique identifier | — |
| `Age` | Customer age | 18–70 |
| `Gender` | Male / Female | — |
| `Annual_Income` | Annual income (USD) | $15K–$140K |
| `Spending_Score` | Mall-assigned spending score | 1–100 |
| `Purchase_Frequency` | Purchases per year | — |
| `Avg_Order_Value` | Average order value (USD) | — |
| `Days_Since_Last_Purchase` | Recency of last purchase | — |
| `Total_Spend` | Total lifetime spending (USD) | — |
| `Product_Category_Preference` | Preferred product category | — |

---

## 🎯 Results — 4 Customer Segments

| Segment | Profile | Strategy |
|---------|---------|----------|
| 💰 **Budget-Conscious** | Low income, low spending | Value deals, discount campaigns |
| ⭐ **High-Value Loyalists** | High income, high spending, frequent | VIP programs, exclusive perks |
| 🛍️ **Occasional Big Spenders** | Moderate frequency, high order values | Re-engagement, premium upsells |
| 🔥 **Young Trendsetters** | Younger, moderate spend, high engagement | Social media, trend-driven marketing |

---

## 🧠 Methodology

1. **Data Preprocessing** — Feature scaling with `StandardScaler`, encoding categorical variables
2. **Optimal K Selection** — Elbow Method + Silhouette Score analysis
3. **K-Means Clustering** — Fitting with optimal K=4 clusters
4. **PCA Reduction** — 2D/3D visualization of high-dimensional clusters
5. **Segment Profiling** — Statistical analysis and business strategy mapping

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 👩‍💻 Author

**Jagruthipriyanka**

Built with ❤️ using Python, scikit-learn, and Chart.js
