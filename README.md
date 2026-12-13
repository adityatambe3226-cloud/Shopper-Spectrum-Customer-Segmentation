# Shopper Spectrum
## Customer Segmentation and Product Recommendations in E-Commerce

### 1. Project Overview
Shopper Spectrum is an e-commerce analytics project that analyzes customer purchasing behavior, performs customer segmentation, and recommends similar products using transaction history.

### 2. Project Objectives
- Analyze e-commerce transaction data.
- Understand customer purchasing patterns.
- Perform Recency, Frequency, and Monetary (RFM) analysis.
- Segment customers using K-Means clustering.
- Build an item-based product recommendation system.
- Develop an interactive Streamlit dashboard.

### 3. Dataset
Dataset: Online Retail

File: online_retail.csv

Columns include InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, and Country.

### 4. Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- SciPy
- Plotly
- Streamlit
- Joblib
- Jupyter Notebook

### 5. Project Workflow
1. Project Setup and Dataset Understanding
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Feature Engineering
5. RFM Analysis
6. Customer Segmentation Using K-Means
7. Product Recommendation System
8. Model Evaluation and Saving
9. Streamlit Dashboard
10. Final Project Completion

### 6. Customer Segmentation Results

| Customer Segment | Customers |
|---|---:|
| High-Value Customers | 1,666 |
| Regular Customers | 2,672 |
| Total | 4,338 |

### 7. Model Evaluation

| Metric | Result |
|---|---:|
| Number of Clusters | 2 |
| Silhouette Score | 0.4328 |
| Davies-Bouldin Score | 0.8925 |
| Calinski-Harabasz Score | 4367.3231 |

### 8. Product Recommendation System
An item-based collaborative filtering approach was implemented using a Customer-Product interaction matrix and cosine similarity to recommend the top five similar products.

### 9. Streamlit Dashboard
The dashboard contains four sections:
1. Project Overview
2. Customer Segmentation
3. Product Recommendations
4. Model Evaluation

### 10. Project Structure
- data/raw/
- data/processed/
- notebooks/
- models/
- outputs/visualizations/
- dashboard/app.py
- requirements.txt
- README.md

### 11. How to Run the Project

Install dependencies:

    pip install -r requirements.txt

Launch the dashboard:

    streamlit run dashboard/app.py

### 12. Conclusion
Shopper Spectrum demonstrates how data analytics and machine learning can support customer segmentation and product recommendations in the e-commerce industry.
