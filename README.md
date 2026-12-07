# ProcureGuard AI – Public e-Procurement Collusion Detection System

## Project Overview

ProcureGuard AI is a machine learning-based system designed to detect suspicious bidding patterns and potential collusion among contractors participating in public e-procurement tenders.

The system analyzes procurement data, contractor relationships, and bidding behaviour using Graph Attention Networks (GATs) and Explainable AI (XAI) techniques.

It provides an interactive dashboard to help procurement auditors identify suspicious bidders, explore possible cartel networks, and investigate individual tenders.

## Objectives

- Detect potential collusion among contractors.
- Identify suspicious bidding patterns.
- Analyze repeated co-bidding relationships.
- Detect possible cartel groups.
- Explain suspicious predictions using AI techniques.
- Support transparency in public procurement.

## Features

### 1. Executive Overview
Displays overall tender statistics, bidder information, suspicious bidders, detected cartel rings, and procurement insights.

### 2. Interactive Graph Visualizer
Displays contractor relationships through an interactive network graph. Users can explore bidder connections and identify suspicious relationships.

### 3. Collusive Rings & Cartels
Identifies groups of contractors with repeated bidding relationships and displays their bidding and winning patterns.

### 4. Auditor SHAP & XAI Inspector
Explains why a bidder is classified as suspicious using SHAP values, feature importance, and GAT attention weights.

### 5. Tender Forensic Deep-Dive
Provides detailed information about individual tenders, submitted bids, winning bidders, and suspicious bidding patterns.

### 6. Model Evaluation & Metrics
Displays model performance using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.

## Technologies Used

- Python
- Machine Learning
- Graph Attention Networks (GAT)
- Explainable Artificial Intelligence (XAI)
- SHAP
- Data Visualization
- Streamlit
- Pandas
- NumPy

## Model Evaluation

| Evaluation Metric | Result |
|-------------------|--------|
| Accuracy          | 92.31% |
| Precision         | 66.67% |
| Recall            | 100% |
| F1-Score          | 0.800  |
| ROC-AUC           | 0.995  |

## Dataset

The project uses procurement-related data to analyze:

- Tender details
- Contractor information
- Submitted bid amounts
- Winning bidder details
- Repeated bidder participation
- Contractor relationships

## System Workflow

1. Collect procurement dataset.
2. Clean and preprocess the data.
3. Analyze contractor bidding behaviour.
4. Identify repeated co-bidding relationships.
5. Construct a contractor relationship graph.
6. Apply Graph Attention Networks.
7. Explain model predictions using SHAP and XAI.
8. Display results through an interactive dashboard.

## Project Outcome

ProcureGuard AI provides an interactive platform for analyzing public procurement data and identifying suspicious bidding behaviour.

It helps auditors investigate contractor relationships, analyze individual tenders, and understand the reasons behind suspicious predictions.

**Note:** The system identifies potential collusion indicators. Its predictions are intended to support further investigation and do not establish proof of illegal activity.

## Future Enhancements

- Integration with real-time procurement data.
- Support for additional states and departments.
- Improved machine learning models.
- Automated audit report generation.
- Real-time suspicious bidding alerts.
- Advanced network analysis.

## Author

**Santhosh Paningapalli**

Master of Computer Applications (MCA)

**Project:** Public e-Procurement Collusion Detection System
