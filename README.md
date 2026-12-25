# Agentic AI-Based Medical Assessment and Triage System

An AI-powered preliminary medical assessment system that combines a multi-agent architecture, Retrieval-Augmented Generation (RAG), machine learning-based disease prediction, and safety-aware triage to analyse user-reported symptoms and provide structured medical information.

**Repository:** [GitHub – Agentic AI Medical Assessment System](https://github.com/harshitavashisht24-png/Agentic-ai-medical-diagnosis)

---

## 1. Project Overview

Traditional medical chatbots often rely on a single language model to generate responses, which can result in unsupported medical information, incomplete symptom analysis, and insufficient consideration of emergency warning signs.

This project proposes an **Agentic AI-Based Medical Assessment and Triage System** that separates the assessment process into specialized agents.

The system analyses user-reported symptoms through natural language processing, identifies missing information, retrieves relevant medical knowledge using RAG, performs safety assessments, and integrates a Random Forest machine learning model to estimate possible disease categories from structured symptoms.

The system combines two complementary approaches:

- **Agentic AI and RAG:** For symptom understanding, clarification, medical knowledge retrieval, and structured assessment.
- **Machine Learning:** For experimental disease-category prediction using a Random Forest classifier.

The application is developed as an academic prototype and is intended for preliminary medical information and educational purposes.

## 2. Project Objectives

The primary objectives are:

1. Develop a multi-agent system for analysing user-reported symptoms.
2. Extract symptoms and relevant information from natural-language inputs.
3. Identify missing information and generate clarification questions.
4. Retrieve relevant medical information using Retrieval-Augmented Generation.
5. Implement safety checks for potential emergency warning signs.
6. Integrate a Random Forest model for symptom-based disease-category prediction.
7. Evaluate symptom extraction, disease prediction, and safety components using structured test datasets.
8. Develop an interactive interface for preliminary medical assessment.

## 3. System Architecture

The system consists of multiple specialized components that work together to generate a structured assessment.

### Overall Workflow

```text
             USER INPUT
                 |
                 v
         SYMPTOM EXTRACTION
                 |
                 v
          CLARIFICATION
                 |
                 v
          SAFETY / TRIAGE
                 |
                 v
          SPECIALTY ROUTER
                 |
          +------+------+
          |             |
          v             v
      MEDICAL RAG   DISEASE PREDICTION
          |         RANDOM FOREST
          |             |
          +------+------+
                 |
                 v
       STRUCTURED ASSESSMENT
                 |
                 v
         STREAMLIT INTERFACE
```

The machine learning prediction and RAG-based assessment provide complementary information. The predicted disease category is an experimental model output and is not treated as a confirmed diagnosis.

## 4. Multi-Agent Architecture

The system uses specialized agents, each responsible for a particular stage of the assessment process.

### 4.1 Symptom Extraction Agent

The Symptom Extraction Agent processes natural-language descriptions and extracts structured symptom information.

Its responsibilities include:

- Identifying reported symptoms.
- Extracting symptom duration.
- Identifying severity when available.
- Processing different ways of describing symptoms.
- Handling relevant natural-language and Hinglish expressions.

### 4.2 Clarification Agent

The Clarification Agent identifies missing information that may be relevant to the assessment.

It considers information such as:

- Symptom duration.
- Symptom severity.
- Associated symptoms.
- Relevant medical history.
- Other missing contextual information.

It generates clarification questions to reduce uncertainty before the final assessment.

### 4.3 Safety and Triage Agent

The Safety and Triage Agent evaluates potential emergency warning signs before routine medical assessment.

Its responsibilities include:

- Detecting predefined emergency warning signs.
- Identifying relevant negated symptoms.
- Distinguishing historical symptoms from currently reported symptoms in supported cases.
- Validating structured triage responses.
- Triggering a safe fallback when an LLM response is invalid or incomplete.

The triage output uses four levels:

- LOW
- MODERATE
- HIGH
- EMERGENCY

The system is designed to prioritize appropriate professional medical evaluation when serious warning signs are identified.

### 4.4 Specialty Routing Agent

The Specialty Router classifies the extracted symptoms into relevant medical domains.

Supported domains include:

- Infectious Diseases
- Respiratory
- Neurology
- General

The selected specialty helps guide the medical knowledge retrieval process.

### 4.5 Medical Knowledge Retrieval Agent

This component retrieves relevant information from the medical knowledge base using ChromaDB.

It performs similarity-based retrieval and supplies relevant document context to the language model for generating a grounded response.

## 5. Retrieval-Augmented Generation (RAG)

The project uses Retrieval-Augmented Generation to provide medical information based on stored knowledge documents rather than relying exclusively on the language model's internal knowledge.

### RAG Pipeline

```text
       MEDICAL KNOWLEDGE DOCUMENTS
                   |
                   v
            DOCUMENT LOADING
                   |
                   v
             TEXT CHUNKING
                   |
                   v
          EMBEDDING GENERATION
                   |
                   v
          CHROMADB VECTOR STORE
                   |
                   v
             USER QUERY
                   |
                   v
          QUERY EMBEDDING
                   |
                   v
           SIMILARITY SEARCH
                   |
                   v
          TOP-K DOCUMENTS
                   |
                   v
          LLM RESPONSE GENERATION
                   |
                   v
          GROUNDED INFORMATION
```

### RAG Implementation Details

- Vector database: ChromaDB
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Retrieval configuration: Top 3 relevant chunks (`k=3`)
- Knowledge storage: Persistent ChromaDB vector database
- Generation model: Groq-hosted `openai/gpt-oss-20b`

The knowledge base currently contains eight medical knowledge documents covering:

1. Asthma
2. Common Cold
3. Dengue
4. Influenza
5. Malaria
6. Migraine
7. Pneumonia
8. Typhoid

The retrieved documents provide contextual information for generating the final response.

## 6. Machine Learning-Based Disease Prediction

An additional machine learning module has been integrated to estimate possible disease categories from structured symptom inputs.

### Algorithm

**Random Forest Classifier**

Random Forest is an ensemble learning algorithm that combines multiple decision trees to generate a classification result.

### Dataset Information

The disease prediction dataset contains:

| Parameter | Value |
|---|---:|
| Original records | 4,920 |
| Original symptom features | 131 |
| Disease classes | 41 |
| Duplicate records removed | 4,616 |
| Remaining unique symptom patterns | 304 |

The dataset is audited and processed before model training to reduce duplicate symptom patterns.

### Model Implementation

The model development process includes:

1. Dataset inspection and preprocessing.
2. Duplicate symptom-pattern identification.
3. Feature and target separation.
4. Model training.
5. Model comparison.
6. Hyperparameter evaluation.
7. Holdout evaluation.
8. Nested cross-validation.
9. Robustness and sensitivity analysis.
10. Model serialization and integration into the application.

### Model Artifacts

The trained model and its associated metadata are stored in:

```text
evaluation/
└── disease_prediction/
    ├── models/
    │   ├── best_model.pkl
    │   └── model_metadata.json
    │
    ├── Training.csv
    ├── Testing.csv
    ├── train_models.py
    ├── evaluate_holdout.py
    ├── nested_evaluation.py
    ├── robust_evaluation.py
    └── robustness_analysis.py
```

The trained model is loaded by the Disease Prediction Agent to generate experimental predictions from structured symptom inputs.

**Important:** Dataset-level classification performance does not establish real-world clinical accuracy. The model requires further independent validation before any clinical use.

## 7. Dataset and Evaluation Framework

The project includes multiple datasets and evaluation components to assess different parts of the system.

### 7.1 Symptom Extraction Evaluation Dataset

Location:

`evaluation/dataset/test_cases.json`

The dataset contains **207 manually structured test cases** across different evaluation categories.

| Category | Test Cases |
|---|---:|
| Typical symptoms | 64 |
| Overlapping symptoms | 24 |
| Vague descriptions | 15 |
| Hinglish inputs | 16 |
| Noisy inputs | 16 |
| Unsupported symptoms | 16 |
| Near-miss cases | 8 |
| Emergency cases within knowledge base | 22 |
| Emergency cases outside knowledge base | 6 |
| Out-of-scope cases | 12 |
| Adversarial cases | 8 |
| **Total** | **207** |

The dataset evaluates symptom extraction under different input conditions, including natural-language variations, incomplete descriptions, and challenging cases.

### 7.2 Disease Prediction Dataset

Location:

`evaluation/disease_prediction/`

Contains:

- `Training.csv`
- `Testing.csv`
- Dataset audit results.
- Holdout evaluation outputs.
- Classification reports.
- Confusion matrices.
- Cross-validation results.
- Robustness and sensitivity analysis results.

### 7.3 Safety and Triage Evaluation

The safety component is evaluated using dedicated test cases for emergency detection and response validation.

The offline emergency detection tests cover:

- Severe breathing difficulty.
- Severe chest pain.
- Sudden facial drooping.
- Unconsciousness.
- Active seizures.
- Severe bleeding.
- Negated emergency symptoms.
- Historical symptoms.
- Multiple warning signs.
- Symptoms reported for another person.

The validation tests also check incomplete or invalid triage responses and whether the system activates its fallback mechanism.

## 8. Implementation and Evaluation Results

The following are the completed offline test results.

### Emergency Detection

| Metric | Result |
|---|---:|
| Total test cases | 24 |
| Passed | 24 |
| Failed | 0 |
| Test pass rate | 100% |

### Triage Response Validation

| Metric | Result |
|---|---:|
| Total test cases | 12 |
| Passed | 12 |
| Failed | 0 |
| Test pass rate | 100% |

### Combined Offline Safety Testing

| Evaluation | Passed | Failed |
|---|---:|---:|
| Emergency detection | 24 | 0 |
| Triage validation | 12 | 0 |
| **Total** | **36** | **0** |

These results demonstrate that all 36 predefined offline test cases passed.

They do not establish clinical safety or guarantee detection of every possible emergency condition.

### Additional Evaluation

The project also includes:

- Symptom extraction evaluation.
- Precision, recall, and F1-score calculation.
- Disease prediction holdout evaluation.
- Nested cross-validation.
- Repeated cross-validation.
- Robustness analysis.
- Feature sensitivity analysis.
- Confusion matrix analysis.

Detailed results are available in the `evaluation/` directory.

## 9. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Streamlit | Interactive web application |
| LangChain | LLM and RAG integration |
| Groq API | Language model inference |
| GPT-OSS-20B | Language generation |
| Hugging Face | Text embedding model |
| Sentence Transformers | Semantic embeddings |
| ChromaDB | Persistent vector database |
| Scikit-learn | Machine learning and evaluation |
| Random Forest | Disease-category prediction |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Matplotlib | Evaluation visualizations |
| JSON / CSV | Dataset and result storage |
| Git and GitHub | Version control |

## 10. Project Directory Structure

```text
AGENTIC MEDICAL DIAGNOSIS/
│
├── agents/
│   ├── symptom_agent.py
│   ├── clarification_agent.py
│   ├── specialty_router.py
│   ├── interactive_agent.py
│   ├── disease_prediction_agent.py
│   │
│   └── Safety/
│       └── triage_agent.py
│
├── app/
│   ├── main.py
│   └── 1_Evaluation_Dashboard.py
│
├── evaluation/
│   ├── dataset/
│   │   ├── test_cases.json
│   │   └── test_cases.csv
│   │
│   ├── disease_prediction/
│   │   ├── Training.csv
│   │   ├── Testing.csv
│   │   ├── models/
│   │   ├── holdout_results/
│   │   ├── results/
│   │   ├── train_models.py
│   │   ├── evaluate_holdout.py
│   │   ├── nested_evaluation.py
│   │   ├── robust_evaluation.py
│   │   └── robustness_analysis.py
│   │
│   ├── data/
│   ├── public_results/
│   ├── build_dataset.py
│   ├── calculate_metrics.py
│   ├── test_symptom_agent.py
│   ├── test_triage_agent.py
│   ├── symptom_test_results.csv
│   └── triage_results.csv
│
├── medical_knowledge/
│   ├── asthma.txt
│   ├── common_cold.txt
│   ├── dengue.txt
│   ├── influenza.txt
│   ├── malaria.txt
│   ├── migraine.txt
│   ├── pneumonia.txt
│   └── typhoid.txt
│
├── rag/
│   └── rag_pipeline.py
│
├── requirements.txt
├── .gitignore
├── README.md
└── .env
```

*Note: This is a representative structure of the major project components. Some additional files and subdirectories are omitted for readability.*

## 11. Installation and Setup

### Prerequisites

- Python 3.10 or later.
- Git.
- Internet connection.
- Groq API key.

### Step 1: Clone the Repository

```bash
git clone https://github.com/harshitavashisht24-png/Agentic-ai-medical-diagnosis.git
```

### Step 2: Navigate to the Project

```bash
cd Agentic-ai-medical-diagnosis
```

### Step 3: Switch to the Major Development Branch

```bash
git checkout major-development
```

### Step 4: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

For Linux/macOS:

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Configure Environment Variables

Create a `.env` file in the project root directory.

Add:

```env
GROQ_API_KEY=your_groq_api_key
```

Replace the placeholder with your own API key.

**Security:** Never upload your actual API key or `.env` file to GitHub.

### Step 7: Run the Application

```bash
python -m streamlit run app/main.py
```

Open the application in your browser:

```text
http://localhost:8501
```

## 12. Running Evaluation Scripts

Run the following commands from the project root directory with the virtual environment activated.

### Emergency Detection and Triage Tests

```bash
python agents/Safety/triage_agent.py
```

### Symptom Extraction Evaluation

```bash
python evaluation/test_symptom_agent.py
```

### Disease Prediction Model Training

```bash
python evaluation/disease_prediction/train_models.py
```

### Holdout Evaluation

```bash
python evaluation/disease_prediction/evaluate_holdout.py
```

### Nested Cross-Validation

```bash
python evaluation/disease_prediction/nested_evaluation.py
```

### Robustness Evaluation

```bash
python evaluation/disease_prediction/robust_evaluation.py
```

### Sensitivity Analysis

```bash
python evaluation/disease_prediction/robustness_analysis.py
```

Refer to individual scripts for their specific inputs, outputs, and execution requirements.

## 13. Dataset Sources and Acknowledgements

The project uses medical knowledge documents and structured symptom-disease datasets for implementation and evaluation.

Dataset source information and attribution details are maintained in the following files:

- `evaluation/PUBLIC_DATASET_GUIDE.md`
- `evaluation/data/SOURCE.txt`
- `evaluation/data/SOURCE_REPO_LICENSE.txt`

The original dataset sources, applicable licenses, and attribution requirements should be respected when reusing or redistributing the data.

The medical knowledge base includes documents covering eight conditions. Refer to the corresponding source information in the repository.

## 14. Limitations

The current implementation has the following limitations:

1. The medical knowledge base covers a limited number of conditions.
2. Disease prediction depends on the quality and coverage of the available dataset.
3. The Random Forest model has not been clinically validated.
4. LLM-generated responses may contain inaccuracies despite retrieval grounding and validation mechanisms.
5. Emergency detection is based on predefined patterns and cannot identify every possible emergency.
6. The application depends on external LLM API availability for its language-model-powered components.
7. Offline safety tests do not establish real-world clinical performance.
8. The system does not replace medical history assessment or professional examination.

## 15. Future Scope

Potential improvements include:

- Expanding the medical knowledge base.
- Adding more disease categories and specialties.
- Improving symptom extraction and clarification.
- Expanding emergency warning-sign coverage.
- Evaluating additional machine learning algorithms.
- Testing on independent external datasets.
- Improving RAG retrieval quality.
- Conducting more extensive response-quality evaluations.
- Improving reliability of live LLM-based safety assessment.
- Developing a FastAPI backend.
- Adding secure user authentication and session management.
- Conducting expert review and validation before any clinical deployment.

## 16. Medical Disclaimer

**This project is an academic prototype developed for research and educational purposes.**

It provides preliminary symptom-based medical information and experimental disease-category predictions.

It does not provide confirmed medical diagnoses, prescribe medications, recommend treatments, or replace a qualified healthcare professional.

The predictions generated by the machine learning model are experimental and should not be used as the basis for medical decisions.

The safety and triage components are not clinically validated and cannot guarantee detection of all emergency conditions.

Anyone experiencing serious or emergency symptoms should seek immediate professional medical attention.

## 17. Project Information

**Project Title:** Agentic AI-Based Medical Assessment and Triage System

**Domain:** Artificial Intelligence, Machine Learning, Natural Language Processing, and Healthcare Technology

**Core Areas:**
- Agentic AI
- Multi-Agent Systems
- Retrieval-Augmented Generation
- Natural Language Processing
- Machine Learning
- Medical Information Retrieval
- Safety and Triage Assessment

**Developer:** Harshita Vashisht
               Aryaa Chopra

**GitHub:** [harshitavashisht24-png](https://github.com/harshitavashisht24-png)

---

## Conclusion

The Agentic AI-Based Medical Assessment and Triage System demonstrates the integration of multi-agent AI, Retrieval-Augmented Generation, vector databases, and machine learning within a single application.

By combining natural-language symptom analysis, clarification, medical knowledge retrieval, safety assessment, and Random Forest-based disease-category prediction, the project explores a structured approach to preliminary medical information systems.

The implementation also incorporates dedicated evaluation datasets, model validation experiments, robustness analysis, and offline safety testing.

The project provides a foundation for further research into reliable, explainable, and safety-aware AI-assisted medical information systems.
