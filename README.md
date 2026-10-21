# Real-Time Network Analysis

A Streamlit-based cybersecurity analysis workspace for the UNSW-NB15
intrusion-detection dataset. The application combines deterministic pandas
analysis, retrieval-augmented assistance, anomaly-oriented stream replay, and
Gemini-generated investigation guidance.

> This project analyzes a static research dataset. It is not a live monitoring
> or intrusion-prevention system.

## Features

- **Analyst Q&A** — dataset-grounded protocol, service, attack-category, and
  traffic-pattern analysis.
- **Real-Time Monitor** — replay-style batch analysis with anomaly scoring,
  drift views, incident clustering, and optional LLM incident briefs.
- **Attack Storyline Reconstructor** — evidence-based grouping of related
  suspicious records with relationship explanations and a grounded Gemini
  investigation report.

## How the Attack Storyline Reconstructor Works

Choose an attack-labeled seed record from the **Attack Storyline** tab. The
feature identifies other suspicious records that share at least two available
traffic characteristics, including attack category, protocol, service, and
connection state. Matching connection-context fields contribute to a displayed
relationship score, and every record link includes its supporting evidence.

The bundled CSV does not contain reliable timestamps or endpoint IP addresses.
Consequently, the feature presents an **unordered evidence set**, not a claimed
attack timeline or causal chain. Gemini reports are restricted to the selected
records and explicitly distinguish observed facts from hypotheses.

## Technology

- Python, Streamlit, and pandas
- LangChain, Google Gemini, and Chroma
- HuggingFace sentence-transformers and PyTorch

## Prerequisites

- Python 3.11 is recommended.
- Git LFS must be installed to download the dataset files.
- A Google Gemini API key is optional for AI-generated responses and reports.

## Setup

1. Clone the repository:

```bash
git clone https://github.com/kritii10/Real-Time-Network-Analysis.git
cd Real-Time-Network-Analysis
```

2. Install Git LFS and download the dataset files:

```bash
git lfs install
git lfs pull
```

3. Create and activate a virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `.venv\\Scripts\\Activate.ps1`.

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Configure Gemini (optional):

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Then edit `.streamlit/secrets.toml` and add your real key:

```toml
GOOGLE_API_KEY = "your-real-key"
GEMINI_MODEL = "gemini-2.5-flash"
```

6. Build the local Chroma vector database for retrieval features:

```bash
python build_chroma_db.py
```

7. Run the application:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, select **Attack Storyline**, choose a
seed record, and select **Reconstruct Evidence Set**. Use **Generate grounded
Gemini report** after configuring your key.

## Project Structure

- `app.py` — main Streamlit application and analysis views
- `storyline.py` — standalone evidence-linking and report-context logic
- `build_chroma_db.py` — local Chroma vector database builder
- `requirements.txt` — Python dependencies
- `.streamlit/secrets.toml.example` — safe local secrets template
- `chroma_db/` — generated local vector database (not committed)

## Notes

- Never commit `.streamlit/secrets.toml` or a real API key.
- Do not commit `.venv/` or `chroma_db/`.
- If dataset files appear as small Git LFS pointer files, run `git lfs pull`.
- The Gemini integration requires network access and a valid Google API key.

## License

MIT License
