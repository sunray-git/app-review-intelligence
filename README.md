# App Review Intelligence

Automated pipeline to scrape app store reviews, classify sentiment, generate reports,
and optionally file Jira bug tickets — for any app on iOS or Android.

---

## User Flow

```mermaid
flowchart TD
    A([User runs run_pipeline.py\n--app 'Signal' --platform ios --days 30])
    A --> B{App in\napps.yaml?}

    B -- Yes --> D
    B -- No --> C[Search App Store / Play Store\nDisplay top matches\nUser picks one → saved to apps.yaml]
    C --> D[Fetch reviews from store\nfiltered to last N days]

    D --> E[Run sentiment analysis\nPositive · Neutral · Negative]

    E --> F[Generate report package\nExcel + Charts + PDF → ZIP]

    F --> G{--create-jira-tickets\nflag set?}

    G -- No --> H([Done\nOutput: AppName_Package.zip])

    G -- Yes --> I[Group negative reviews\nby theme]
    I --> J{Title generation\nauto-selected}

    J -- OPENAI_API_KEY set --> K[GPT-3.5 title]
    J -- OLLAMA_MODEL set --> L[Local LLM title]
    J -- Neither --> M[Rule-based title]

    K & L & M --> N{--dry-run?}
    N -- Yes --> O[Simulate tickets\nno POST to Jira]
    N -- No --> P[POST bug tickets\nto Jira project]

    O & P --> Q([Done\nOutput: ZIP + jira_report.xlsx])
```

---

## Architecture

```mermaid
flowchart LR

    subgraph entry["Entry Point"]
        RP["run_pipeline.py\n--app --platform --days\n--create-jira-tickets --dry-run"]
    end

    subgraph cfg["Config Layer"]
        AY["config/apps.yaml\nApp name → store IDs\nauto-populated on first run"]
        JY["config/jira.yaml\nProject key, issue type\ncustom fields"]
        ENV[".env\nJira credentials\nOpenAI / Ollama keys"]
    end

    subgraph lookup["lookup/"]
        AL["app_lookup.py\nSearch iTunes API\nSearch Google Play API"]
    end

    subgraph ext["External APIs — no auth required"]
        ITS["Apple iTunes\nSearch + RSS"]
        GPS["Google Play\nSearch + Reviews"]
    end

    subgraph scrapers["scrapers/"]
        AS["android_scraper.py\nFetches by package ID"]
        IS["ios_scraper.py\nFetches by numeric app ID"]
    end

    subgraph sentiment["sentiment/"]
        PR["predict.py\nDistilBERT inference\nPositive · Neutral · Negative"]
        TR["train.py\nFine-tune on labeled CSV"]
        MD[("model/\nweights — gitignored\ntrain locally")]
    end

    subgraph reports["reports/"]
        GR["generate.py\nRating chart · Sentiment pie\nWord cloud · PDF · Excel → ZIP"]
    end

    subgraph jira["jira_integration/"]
        CT["create_tickets.py\nGroup by theme\nGenerate titles\nPOST to Jira REST API"]
    end

    subgraph titletier["Title Generation — auto-selected"]
        OA["OpenAI GPT-3.5\nbest quality\nrequires API key"]
        OL["Ollama local LLM\nfree · private\nrequires ollama running"]
        RB["Rule-based\nalways available\nno dependencies"]
    end

    subgraph output["Outputs"]
        ZIP["AppName_Package.zip\nExcel + PDF + Charts"]
        XLS["jira_report.xlsx\nticket summary"]
        JIR[("Jira\nBug Tickets")]
    end

    RP -->|unknown app| AL
    AL <-->|search| ITS
    AL <-->|search| GPS
    AL -->|save IDs| AY
    AY -->|read IDs| RP

    RP --> AS & IS
    AS <-->|fetch reviews| GPS
    IS <-->|fetch reviews| ITS

    AS & IS -->|DataFrame| PR
    TR -->|saves weights| MD
    MD -->|loads| PR

    PR -->|annotated DataFrame| GR
    GR --> ZIP

    PR -->|negative reviews| CT
    CT -->|reads| JY & ENV
    CT --> OA & OL & RB
    OA & OL & RB -->|title| CT
    CT --> JIR
    CT --> XLS
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the sentiment model (one-time)
python -m sentiment.train --data_path trainingdata.csv --output_dir sentiment/model

# 3. Run — first run will prompt you to pick the app from search results
python run_pipeline.py --app "Signal" --platform both --days 30

# With Jira ticket creation
python run_pipeline.py --app "Signal" --platform both --days 30 --create-jira-tickets

# Dry-run (builds tickets, does not POST to Jira)
python run_pipeline.py --app "Signal" --platform both --days 30 --create-jira-tickets --dry-run
```

## Setup

```bash
cp .env.example .env
# Edit .env — only needed if using --create-jira-tickets
```

Edit `config/jira.yaml` with your Jira project key before creating tickets.

## Sentiment Model

The pipeline requires a fine-tuned DistilBERT model in `sentiment/model/`.
Training data must be a CSV with two columns: `review_text` and `sentiment`
(values: `Positive`, `Neutral`, `Negative`).

Model weights are gitignored — train once and keep locally.
