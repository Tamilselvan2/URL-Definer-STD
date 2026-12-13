# URL Definer

## Description

URL Definer is a Flask web application designed to improve link safety, privacy, and readability by cleaning tracking parameters, simplifying URLs for popular platforms, and classifying links as **Safe** or **Spam**.

## Main Functionalities

*   **URL Cleaning**: Removes tracking parameters (such as `utm_source`, `fbclid`, `gclid`, `msclkid`, `igshid`) and URL fragments (`#...`) to protect privacy.
*   **URL Simplification**: Shortens and normalizes URLs for supported domains (YouTube / `youtu.be`, Amazon, Flipkart, Instagram, and Twitter / X) while stripping query strings and fragments from generic links.
*   **URL Classification**: Categorizes URLs as `Safe` or `Spam` using a local dataset lookup (`dataset.csv`), rule-based suspicious keyword checks (`features.py`), a trained Support Vector Machine (SVM) pipeline (`url_classifier.pkl`), and an optional VirusTotal API fallback when SVM confidence is below 75%.
*   **URL Summary (Optional)**: Generates a concise page summary using the Google Generative AI API when `GENAI_API_KEY` is configured (social/video platforms such as YouTube, Instagram, and Twitter/X return a predefined message).
*   **URL Validation & Reachability**: Checks URL format (`validators`) and follows redirects via `requests`.

## How it Works

1.  **User Input**: The user submits a URL in the web interface (`templates/index.html`).
2.  **Dataset Lookup & Survey**:
    *   The backend (`/analyze`) checks `dataset.csv` for an existing label (`Safe` / `Spam`).
    *   If not found, the user is prompted whether they recognize the site (`Known` / `Unknown`). Known site feedback is saved to `dataset.csv` and triggers background retraining.
3.  **Analysis Pipeline**:
    *   **Redirect Resolution & Cleaning**: Resolves redirects, strips tracking parameters, and simplifies known domain paths.
    *   **Classification**: Uses the SVM classifier (combining TF-IDF features and handcrafted URL attributes from `features.py`). Predictions with `< 75%` confidence fall back to the VirusTotal API if `VT_API_KEY` is set.
    *   **Summarization**: Summarizes reachable `Safe` pages when `ENABLE_SUMMARY` is enabled and `GENAI_API_KEY` is configured.
4.  **User Feedback (`/report`)**: Users can report misclassifications, updating `dataset.csv` and scheduling background retraining.

## Technologies Used

*   **Frontend**: HTML5, CSS3, JavaScript (`templates/index.html`)
*   **Backend**: Flask, Flask-Limiter (20 requests/hour on `/analyze` and `/report`), Flask-WTF, Gunicorn
*   **URL Processing**: `urllib.parse`, `re`, `requests`, `validators`
*   **Machine Learning**: `scikit-learn` (linear SVM + `TfidfVectorizer` + `FeatureUnion`), `joblib`, `pandas`, `numpy`
*   **External APIs (Optional)**: Google Generative AI (`GENAI_API_KEY`), VirusTotal (`VT_API_KEY`)

## Local Setup & Usage

### 1. Clone and install dependencies

```bash
git clone https://github.com/Tamilselvan2/URL-definer.git
cd URL-definer
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For development and testing tools (`pytest`, `pytest-cov`, `black`, `flake8`, `mypy`), install:

```bash
pip install -r requirements-dev.txt
```

### 2. Configure environment variables (optional)

`app.py` automatically loads a `.env` file from the project root via `python-dotenv`. Create `.env` or export variables in your shell as needed:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GENAI_API_KEY` | *(unset)* | Google Generative AI API key for page summarization. |
| `VT_API_KEY` | *(unset)* | VirusTotal v2 API key for low-confidence (`< 75%`) classification fallback. |
| `ENABLE_SUMMARY` | `true` | Set to `false` (or `0`/`no`) to disable AI page summarization. |
| `SECRET_KEY` | Random per startup | Flask secret key for sessions/CSRF protection. |
| `PORT` | `5000` | Port used when running `python app.py`. |
| `FLASK_ENV` | *(unset)* | Set to `development` to enable Flask debug mode. |

### 3. Train the model (if needed)

Pre-trained model artifacts (`url_classifier.pkl` and `feature_extractor.pkl`) are included in the repository. To retrain them offline from `dataset.csv`:

```bash
python scripts/train.py
```

### 4. Run the application

*   **Local development server:**
    ```bash
    python app.py
    ```
    Then open `http://127.0.0.1:5000/` in your browser.
*   **Production (e.g., Render via `Procfile` / `render.json`):**
    ```bash
    bash build.sh
    gunicorn app:app
    ```
*   **Optional keepalive pinger (`scripts/keepalive.py`):**
    ```bash
    python scripts/keepalive.py --url https://your-app-url.example.com --interval 600
    ```
    Supports `--once` for a single check, or `KEEPALIVE_URL` / `KEEPALIVE_INTERVAL` environment variables.

## Running Tests

Run the unit test suite with `pytest`:

```bash
python -m pytest tests/
```

## Project Structure

```text
URL-definer/
├── app.py                  # Flask application and routes (/, /analyze, /report)
├── features.py             # Handcrafted URL feature extraction and suspicious keywords
├── dataset.csv             # Labeled URL dataset (Safe / Spam)
├── scripts/
│   ├── train.py            # Offline SVM training script
│   └── keepalive.py        # Optional keepalive pinger script
├── templates/
│   └── index.html          # Frontend web UI
├── tests/
│   └── test_url_processing.py
├── build.sh                # Render build script
├── Procfile                # Gunicorn process definition
├── render.json             # Render deployment configuration
├── requirements.txt        # Application dependencies
└── requirements-dev.txt    # Development and testing dependencies
```

## Contributing

Contributions are welcome! Please fork the repository, create a feature branch, and submit a pull request with your changes. For major changes, open an issue first to discuss what you would like to change, and ensure existing tests pass (`python -m pytest tests/`).
