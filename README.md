# ADIS – Autonomous Data Intelligence System

An AI-powered data analytics system designed to automate the process of data preparation, exploratory data analysis, feature engineering, machine learning and insight generation.

## 1. Project Overview

**ADIS (Autonomous Data Intelligence System)** aims to simplify and automate the traditional data analysis process.

Normally, a data analyst performs several tasks manually, such as:
- Loading and understanding datasets.
- Identifying missing values and duplicate records.
- Cleaning and transforming data.
- Performing Exploratory Data Analysis (EDA).
- Creating meaningful features.
- Applying machine learning algorithms.
- Generating reports and interpreting results.

ADIS brings these activities together through an automated workflow using Python, n8n and AI technologies.

The goal is to reduce repetitive manual work and make data analysis more efficient and accessible.

## 2. Objectives

- Automate dataset ingestion and processing.
- Identify data-quality issues.
- Perform automated data cleaning.
- Generate meaningful features through feature engineering.
- Perform Exploratory Data Analysis.
- Calculate statistical summaries and KPIs.
- Apply machine learning techniques where appropriate.
- Generate AI-assisted explanations of analytical findings.
- Store analytical outputs for future use.
- Generate understandable reports and visualizations.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming and data processing |
| Pandas | Data manipulation and cleaning |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| n8n | Workflow automation and orchestration |
| FastAPI | API development and communication |
| Ollama | Locally hosted AI language model |
| PostgreSQL | Database and result storage |
| Matplotlib | Data visualization |
| Plotly | Interactive visualizations |
| Git & GitHub | Version control and project management |
| VS Code | Development environment |

## 4. System Architecture

ADIS follows a modular architecture in which different technologies handle different responsibilities.

### Architecture Flow

User Dataset Upload  
↓  
n8n Workflow Trigger  
↓  
Dataset Ingestion  
↓  
Python API (FastAPI)  
↓  
Data Profiling and Validation  
↓  
Data Cleaning  
↓  
Feature Engineering  
↓  
Exploratory Data Analysis  
↓  
Machine Learning  
↓  
AI Interpretation using Ollama  
↓  
PostgreSQL Storage  
↓  
Reports and Visualizations

### Component Responsibilities

**1. n8n – Workflow Orchestration**

n8n coordinates the complete workflow. It manages triggers, connects different services, sends requests to APIs and controls the execution sequence.

**2. Python – Data Processing**

Python performs the main analytical operations, including data cleaning, transformation, statistical analysis and feature engineering.

**3. FastAPI – Communication Layer**

FastAPI provides API endpoints that allow n8n and Python processing modules to communicate through HTTP requests and responses.

**4. Machine Learning – Predictive Analysis**

Scikit-learn can be used to implement suitable machine learning algorithms for classification, regression and clustering.

**5. Ollama – AI Interpretation**

Ollama runs a language model locally. It can interpret analytical results and generate understandable explanations based on the evidence supplied to it.

**6. PostgreSQL – Data Storage**

PostgreSQL stores structured information such as dataset metadata, analytical results, KPIs and processing information.

**7. Visualization**

Matplotlib and Plotly can be used to generate charts and communicate analytical findings.

## 5. Working Workflow

### Step 1: Dataset Ingestion

The system accepts structured datasets such as CSV and Excel files.

### Step 2: Data Profiling

Python examines the dataset to identify:

- Number of rows and columns.
- Column names and data types.
- Missing values.
- Duplicate records.
- Unique values.
- Statistical summaries.
- Potentially invalid or unusual values.

### Step 3: Data Cleaning

Python applies predefined cleaning rules based on the dataset and business requirements.

Operations may include:

- Handling missing values.
- Identifying duplicate records.
- Correcting data types.
- Handling inconsistent values.
- Detecting outliers.
- Validating data quality.

### Step 4: Feature Engineering

Feature engineering creates meaningful new columns from existing information.

Examples:

- Extracting month and year from dates.
- Calculating total sales.
- Calculating delivery duration.
- Creating useful numerical or categorical features.

The features are selected according to the dataset and analytical objective.

### Step 5: Exploratory Data Analysis (EDA)

EDA helps understand patterns and relationships within the dataset.

It includes:

- Descriptive statistics.
- Distribution analysis.
- Correlation analysis.
- Trend analysis.
- Outlier detection.
- Data visualization.

### Step 6: Machine Learning

Suitable machine learning techniques can be applied depending on the problem.

Examples:

- Regression for predicting numerical values.
- Classification for predicting categories.
- Clustering for grouping similar records.

### Step 7: AI-Based Interpretation

Analytical findings can be passed to Ollama, which generates natural-language explanations of the results.

AI interpretation is based on calculated analytical evidence rather than replacing the actual statistical calculations.

### Step 8: Storage and Reporting

The resulting information can be stored in PostgreSQL and presented through reports and visualizations.

## 6. API Integration

APIs provide communication between the different components of ADIS.

For example:

1. n8n initiates a workflow.
2. The HTTP Request node sends an HTTP request to a Python API.
3. FastAPI receives the request.
4. Python performs the requested processing.
5. Python returns the results in JSON format.
6. n8n receives the response and continues the workflow.

Example API response:

```json
{
  "status": "success",
  "message": "Dataset analysis completed",
  "total_rows": 112650,
  "total_columns": 25
}
```

Note: This is an illustrative response format. Actual API responses depend on the implemented processing modules.

## 7. Dataset Used

The project development includes an Order Items dataset.

### Dataset Information

| Attribute | Details |
|---|---:|
| Dataset | Order Items |
| Total Records | 112,650 |
| Original Columns | 7 |
| File Size | Approximately 18.12 MB |
| Missing Values | 0 |
| Exact Duplicate Rows | 0 |
| Repeated Order IDs | 13,984 |
| Columns After Feature Engineering | 25 |

**Important:** Repeated Order IDs do not necessarily represent duplicate records. Multiple order-item records can belong to the same order.

### Data Preparation

The dataset was examined for missing values, duplicate records and data consistency.

Feature engineering expanded the original dataset from 7 columns to 25 columns through the creation of additional analytical features.

## 8. Error Handling and Validation

Data processing systems must handle unexpected situations.

ADIS can incorporate validation mechanisms for:

- Unsupported file formats.
- Missing required columns.
- Invalid data types.
- Empty datasets.
- API communication failures.
- Processing errors.
- Database connection issues.

Error handling can be coordinated through n8n workflow conditions and Python exception handling.

## 9. Project Advantages

- Reduces repetitive manual data preparation.
- Combines data processing and workflow automation.
- Supports scalable, modular development.
- Enables AI-assisted interpretation.
- Provides a structured approach to data analysis.
- Can be extended with additional machine learning models.

## 10. Future Enhancements

- Develop a complete interactive web interface.
- Add support for more dataset formats.
- Implement advanced automated data-quality checks.
- Integrate additional machine learning algorithms.
- Add automated dashboard generation.
- Improve AI-generated analytical explanations.
- Implement user authentication and access control.
- Add scheduled analysis and monitoring.
- Improve processing of large datasets.

## 11. Project Structure

A suggested repository structure:

```text
ADIS/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── python/
│   ├── data_ingestion.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── eda.py
│   └── ml_models.py
│
├── api/
│   └── main.py
│
├── n8n/
│   └── workflows/
│
├── database/
│   └── schema.sql
│
├── reports/
│
├── notebooks/
│
├── requirements.txt
├── README.md
└── .gitignore
```

This is a suggested structure; filenames and folders should match the actual repository implementation.

## 12. Installation and Setup

### Prerequisites

- Python
- VS Code
- Git
- n8n
- PostgreSQL
- Ollama

### Step 1: Clone the Repository

```bash
git clone <your-repository-url>
cd ADIS
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib plotly fastapi uvicorn
```

Install additional packages as required by the implemented modules.

### Step 4: Start the API

Once the FastAPI application is implemented:

```bash
uvicorn api.main:app --reload
```

The API documentation will generally be available at:

```text
http://localhost:8000/docs
```

### Step 5: Start n8n

For a local npm installation:

```bash
n8n start
```

Open:

```text
http://localhost:5678
```

### Step 6: Configure Integrations

Configure the required API endpoints, database credentials and Ollama connection in the appropriate services.

Note: These instructions describe the intended development setup. Actual commands and configuration may vary depending on how the services are installed.

## 13. Learning Outcomes

This project provides practical exposure to:

- Python programming.
- Data preprocessing and analysis.
- Feature engineering.
- Exploratory Data Analysis.
- Machine learning fundamentals.
- REST APIs and HTTP communication.
- Workflow automation using n8n.
- Local LLM integration.
- Database management.
- End-to-end data pipeline design.

## 14. Conclusion

ADIS aims to bring data analytics, automation and artificial intelligence together in a single modular system.

By combining Python for analytical processing, n8n for workflow orchestration, FastAPI for communication and Ollama for AI-assisted interpretation, the project provides a foundation for building an automated data intelligence solution.

---

**Project Name:** ADIS – Autonomous Data Intelligence System  
**Domain:** Data Analytics | Artificial Intelligence | Automation  
**Primary Language:** Python  
**Workflow Automation:** n8n  
**API Framework:** FastAPI  
**AI Integration:** Ollama

