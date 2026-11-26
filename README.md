# Movie Recommendation and Rating System

A modern dark-themed Python desktop application built with **Tkinter / ttk**, **Pandas**, **NumPy**, and **Matplotlib** backed by official IMDb non-commercial datasets (`datasets.imdbws.com`).

## Project Structure

```text
.
├── main.py             # Application entry point, data cleaning, recommender, charts & GUI
├── scraper.py          # Streams official IMDb .tsv.gz datasets into data/movies.csv
├── data/
│   └── movies.csv      # Top 1,000 IMDb feature movies (numVotes >= 50,000)
├── requirements.txt    # Python dependencies
└── README.md           # Setup and execution instructions
```

## Features

- **Official IMDb Dataset Importer (`scraper.py`)**: Streams `title.ratings.tsv.gz`, `title.basics.tsv.gz`, `title.crew.tsv.gz`, and `name.basics.tsv.gz` from `https://datasets.imdbws.com` (no API key required), filters for feature movies with `numVotes >= 50000`, sorts by rating and votes, and exports the top 1,000 unique titles to `data/movies.csv`.
- **Automatic & On-Demand Sync**: `load_movies()` automatically runs `scraper.py` if `data/movies.csv` is missing, and the header **Sync IMDb Dataset** button refreshes the dataset in a background thread without freezing the UI.
- **Weighted Content Recommendation Engine (`recommend_movies`)**:
  - **70%** Genre Jaccard similarity (`|A ∩ B| / |A ∪ B|`)
  - **20%** Normalized candidate rating (`rating / 10.0`)
  - **10%** Release year closeness (`max(0.0, 1.0 - |year_a - year_b| / 40.0)`)
- **Modern Dark-Mode Dashboard (`MovieApp`)**:
  - Instant live search across all imported IMDb titles and scrollable `Title (Year)` browser
  - Detailed movie card with `Recommend similar movies`, `Show top rated`, and `Clear` actions
  - Scrollable results view showing similarity scores or top-10 ranked titles
  - Embedded Matplotlib analytics (`Genre chart`, `Rating chart`, `Average rating by genre`)

## Prerequisites

- Python 3.10 or higher (with `tkinter` included in the standard Python installation)

## Installation

1. Create and activate a virtual environment (optional, recommended):

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. Install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

1. Populate or refresh the IMDb dataset (optional if `data/movies.csv` already exists):

   ```bash
   python scraper.py
   ```

2. Launch the desktop GUI:

   ```bash
   python main.py
   ```
