# CodeAlpha Device Troubleshooting Chatbot

**Internship task:** FAQ Chatbot for FAQs (Task 2)

A Streamlit chatbot that matches everyday device problems against a troubleshooting FAQ knowledge base. The starter examples cover laptops, Wi-Fi, printers, and phones. It uses NLTK to lowercase, tokenize, and stem text, then uses scikit-learn TF-IDF vectors and cosine similarity to choose a response. A similarity threshold provides a fallback when the best match is weak.

## Requirements

- Python 3.10 or newer. Python 3.12 is available in the current workspace.
- No API key is needed. NLTK's `wordpunct_tokenize` and Porter stemmer run without downloading language data.

## Run on Windows

From this folder in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints a local URL to open in your browser.

## Customize the FAQs

Edit `knowledge_base.json` or upload a UTF-8 JSON file in the sidebar. Use a list of entries with a required `question` and `answer`; `aliases` is an optional list of alternate phrasings:

```json
[
  {
    "question": "How do I submit my project?",
    "aliases": ["Where do I upload the task?"],
    "answer": "Submit it using the form shared by your coordinator."
  }
]
```

The starter knowledge base focuses on basic, non-destructive checks. It directs users to qualified repair for battery swelling, liquid damage, smoke, or burning smells. For device-specific steps, follow the manufacturer's manual.

## How matching works

1. NLTK lowercases, tokenizes, removes punctuation-only tokens, and stems the user's question and FAQ variants.
2. `TfidfVectorizer` creates one vector for each FAQ question or alias.
3. Cosine similarity ranks the candidate entries.
4. If the highest score is below the sidebar threshold, the chatbot asks the user to rephrase instead of returning a weak match.

The displayed similarity score is a ranking signal, not a probability that the answer is correct.

## GitHub submission

The GitHub repository for this task is named `Chatbot-for-FAQs`. Keep the README and sample knowledge base with the source code. The repository is private; share access with your internship coordinator if they need to review it.
