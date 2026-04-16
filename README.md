# LLM-based Network Traffic Analysis System

This project is a Streamlit-based cybersecurity analysis app built on the `UNSW-NB15` intrusion-detection dataset. It combines:

- direct dataframe analysis with `pandas` for exact comparisons and rankings
- semantic retrieval with HuggingFace embeddings + Chroma
- Google Gemini for natural-language explanations and mitigation guidance

The app can answer questions such as:

- `Compare TCP vs UDP traffic patterns in these logs`
- `Which protocol has the highest attack rate?`
- `Which services appear most often in Normal traffic vs DoS traffic?`
- `What mitigation steps fit the attack patterns shown here?`

## Tech Stack

- `Python`: core application language
- `Streamlit`: web UI
- `pandas`: dataset analysis
- `LangChain`: LLM/retrieval orchestration
- `Google Gemini`: natural-language explanations
- `HuggingFace sentence-transformers`: text embeddings
- `Chroma`: vector database for semantic retrieval
- `PyTorch`: embedding model runtime support

## Prerequisites

- Python `3.11` recommended
- Homebrew `git-lfs` installed
- Google Gemini API key

## Setup

1. Clone the repository:

```bash
git clone <your-repo-url>
cd LLM-network-analysis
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

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Create your local secrets file from the example:

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Then edit `.streamlit/secrets.toml` and add your real key:

```toml
GOOGLE_API_KEY = "your-real-key"
GEMINI_MODEL = "gemini-2.5-flash"
```

6. Build the local Chroma vector database:

```bash
python build_chroma_db.py
```

7. Run the app:

```bash
streamlit run app.py
```

## Project Structure

- `app.py`: main application and query-routing logic
- `build_chroma_db.py`: Chroma vector DB builder
- `requirements.txt`: Python dependencies
- `.streamlit/config.toml`: Streamlit app config
- `.streamlit/secrets.toml.example`: sample secrets template
- `chroma_db/`: generated local vector database (not committed)

## Notes

- Do not commit `.streamlit/secrets.toml` with a real API key.
- Do not commit `.venv/` or `chroma_db/`.
- If the dataset files appear as tiny text pointer files, run `git lfs pull`.

## License

MIT License
