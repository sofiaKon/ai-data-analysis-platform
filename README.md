# AI & Data Analysis Platform

A university term project integrating machine learning, computer vision, generative AI and document retrieval into a single interactive Streamlit application.

**Author:** Sofia Kondovina · Student ID: 2555045

## Deployment Status

- **GitHub:** [Source repository](https://github.com/sofiaKon/ai-data-analysis-platform)
- **Live application:** [Open on Streamlit Community Cloud](https://ai-data-analysis-platform-sjveab9qdmmurhtbmdnwxz.streamlit.app/) — deployed; regression testing of the latest API changes is pending.

## Project Modules

| Module | Description | Technologies |
|---|---|---|
| AI Agent | YouTube comment import, queued processing and automatic English reply generation with model fallback | Gemini, YouTube Data API, FastAPI |
| Titanic | Exploratory data analysis, preprocessing, model comparison, cross-validation and hyperparameter optimization | scikit-learn, XGBoost, Optuna |
| MNIST ★ | Handwritten digit recognition, model evaluation and interactive prediction | scikit-learn, NumPy |
| CNN Classification | Cat and dog image classification using transfer learning | PyTorch, ResNet-18 |
| YOLO Detection | Multiple-object detection, structural defect detection, bounding-box visualization and tiled inference | Ultralytics YOLOv8 Nano, custom defect checkpoint |
| RAG Document Q&A | Document upload, multilingual embeddings, hybrid retrieval and source-grounded answers | LangChain, Gemini, BM25, pgvector |

★ MNIST is an additional self-directed project beyond the core assignment.

## Architecture

```mermaid
flowchart TD
    S[Streamlit :8501] --> B["FastAPI :8000<br/>AI Agent<br/>YouTube Integration<br/>Titanic"]
    S --> V["FastAPI :8001<br/>YOLO Object Detection<br/>RAG Document Q&A"]
    S --> M[MNIST local inference]
    S --> C[CNN local inference]
    B --> A[AI Agent and queue worker]
    V --> R[RAG pipeline]
    A --> U[YouTube Data API]
    A --> G[Gemini API]
    R --> G
    A --> D[(Supabase PostgreSQL)]
    R --> D
    B --> F[Model and report assets]
    V --> F
    M --> F
    C --> F
```

The local launcher starts the primary FastAPI service, waits for its health check and starts Streamlit. The second FastAPI service starts on demand when YOLO or RAG is opened. Streamlit imports the selected module on demand. RAG renders only the selected internal view, caches document metadata and statistics for 120 seconds, and invalidates metadata after document changes. Embedding and generation dependencies are loaded lazily. The two APIs separate comment processing and classical ML from computer vision and document retrieval; they run as separate processes.

## REST API Reference

### AI Agent & Machine Learning API — port 8000

| Group | Method | Endpoint |
|---|---|---|
| System | GET | `/` |
| System | GET | `/health` |
| AI Agent | POST | `/webhook/comment` |
| AI Agent | POST | `/ask` |
| AI Agent | GET | `/comments` |
| AI Agent | GET | `/comments/{comment_id}` |
| AI Agent | POST | `/comments/queue-pending` |
| AI Agent | POST | `/comments/{comment_id}/generate-reply` |
| YouTube Integration | POST | `/youtube/import` |
| Titanic | GET | `/ml/titanic/models` |
| Titanic | GET | `/ml/titanic/predictions` |

### Computer Vision & RAG API — port 8001

| Group | Method | Endpoint |
|---|---|---|
| System | GET | `/health` |
| YOLO Object Detection | GET | `/modes` |
| YOLO Object Detection | POST | `/detect` |
| RAG Document Q&A | POST | `/rag/upload` |
| RAG Document Q&A | GET | `/rag/documents` |
| RAG Document Q&A | DELETE | `/rag/documents/{document_id}` |
| RAG Document Q&A | GET | `/rag/statistics` |
| RAG Document Q&A | POST | `/rag/search` |
| RAG Document Q&A | POST | `/rag/ask` |

Total: 20 application endpoints (11 + 9), excluding automatically generated documentation routes.

## Project Structure

```text
term-project/
├── backend/
│   ├── main.py
│   ├── agent_worker.py
│   ├── gemini_service.py
│   ├── storage.py
│   ├── youtube_service.py
│   ├── ml/
│   │   ├── titanic/
│   │   ├── mnist/
│   │   ├── cnn/
│   │   └── yolo/
│   └── rag/
├── frontend/
│   ├── app.py
│   ├── backend_manager.py
│   ├── yolo_manager.py
│   └── sections/
├── data/
├── models/
├── reports/
├── .env.example
├── .gitignore
├── requirements.txt
├── .gitattributes
├── packages.txt                 # Linux system dependencies
├── requirements-lock.txt
└── run_project.py
```

## Installation

Requirements: Python 3.11, Git, a Supabase PostgreSQL database with pgvector, and Gemini and YouTube API credentials.

Install Git LFS before cloning to retrieve the large MNIST checkpoints.

```cmd
git lfs install
git clone https://github.com/sofiaKon/ai-data-analysis-platform.git
cd ai-data-analysis-platform
git lfs pull
python -m venv term_project_env
term_project_env\Scripts\activate.bat
python -m pip install -r requirements.txt
```

For reference, `requirements-lock.txt` records the packages installed in the development environment. CPU-specific PyTorch builds may require installation from the appropriate PyTorch package index.

### Environment Configuration

```cmd
copy .env.example .env
```

Set the following variables in `.env`:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
YOUTUBE_API_KEY=your_youtube_api_key
DATABASE_URL=your_postgresql_connection_string
```

Enable the `vector` extension in the Supabase SQL editor:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

The database must also contain the tables required by the AI Agent and RAG modules. Never commit real API keys or database credentials.

### Run the Application

```cmd
python run_project.py
```

- Streamlit: http://localhost:8501
- Primary API documentation: http://127.0.0.1:8000/docs
- YOLO & RAG API documentation: http://127.0.0.1:8001/docs (open YOLO or RAG first)

Press `Ctrl+C` to stop the launcher.

## Cloud Deployment

**Live demo:** [AI & Data Analysis Platform](https://ai-data-analysis-platform-sjveab9qdmmurhtbmdnwxz.streamlit.app/)

Deploy the GitHub repository on [Streamlit Community Cloud](https://share.streamlit.io/) using the following configuration:

| Setting | Value |
|---|---|
| Repository | `sofiaKon/ai-data-analysis-platform` |
| Branch | `main` |
| Main file path | `frontend/app.py` |
| Python | 3.11 |

The platform starts Streamlit directly; the service managers start the corresponding APIs on demand. Do not use `run_project.py` as the cloud entry point. The application adds the repository root to the Python import path. `packages.txt` specifies Linux system dependencies for computer vision.

In Advanced settings → Secrets, configure root-level TOML values:

```toml
GEMINI_API_KEY = "your_gemini_api_key"
YOUTUBE_API_KEY = "your_youtube_api_key"
DATABASE_URL = "your_postgresql_connection_string"
```

Use a dedicated database and restricted credentials for a public demonstration. Do not expose private documents or production data. Verify backend health, database connectivity and each module after deployment.

## Model and Dataset Assets

The two large MNIST checkpoints (`knn.joblib` and `random_forest.joblib`) are tracked with Git LFS. Other trained checkpoints and evaluation reports are included in the repository. The MNIST EDA requires `data/mnist/mnist.npz`; large training datasets are otherwise excluded. Verify that required data and LFS files are present in the deployed environment.

## Evaluation and Results

| Experiment | Result |
|---|---|
| Titanic — XGBoost | ROC-AUC: 0.8824; PR-AUC: 0.8515 (out-of-fold evaluation) |
| MNIST — KNN | Test accuracy: 97.51% |
| CNN — ResNet-18 | Test accuracy: 98.67% (3,702 correct predictions out of 3,752) |
| YOLOv8 Nano | Pretrained object detection and visual inspection of predictions |
| Structural defects | Custom checkpoint, confidence comparison and tiled inference; evaluation artifacts in `reports/yolo/` |
| RAG | Semantic retrieval, hybrid ranking, source citations and model fallback tested |

The RAG pipeline combines cosine similarity and BM25 using Reciprocal Rank Fusion (RRF). It uses 384-dimensional multilingual embeddings and generates answers with Gemini. A test involving information absent from the uploaded document successfully produced an abstaining answer.

## Limitations

- Cloud CPU and memory limits may affect model loading, inference and simultaneous sessions. Full cloud validation is not yet confirmed.

- Structural defect detection missed the main brick-wall damage in a qualitative test; tiled inference introduced additional false positives. Domain-specific fine-tuning, hard negatives and independent validation are future work. This model is not a validated structural safety assessment.
- Gemini availability and response latency depend on the external API.
- RAG answers may be incomplete or confuse related concepts despite relevant retrieval.
- Large training datasets and virtual environments are excluded from Git. Some modules require locally available datasets, trained checkpoints or generated report assets. Obtain or regenerate missing assets before running those modules.
- The application was developed and tested in a Windows CPU environment. Linux cloud compatibility is being validated.

## Reports

The `reports/` directory contains project evaluation results, figures and screenshots where included in the repository.

Developed for an academic AI and data analysis term project.
