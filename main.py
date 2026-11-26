"""Movie Recommendation and Rating System desktop application."""

from __future__ import annotations

from pathlib import Path
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from scraper import sync_imdb_dataset

REQUIRED_COLUMNS: tuple[str, ...] = (
    "title",
    "genre",
    "year",
    "rating",
    "votes",
    "director",
    "language",
)

# Dark-mode palette constants
BG_PRIMARY = "#0F172A"
BG_CARD = "#1E293B"
BG_INPUT = "#0F172A"
BG_HOVER = "#263449"
BORDER_COLOR = "#334155"
ACCENT_BLUE = "#3B82F6"
ACCENT_BLUE_HOVER = "#2563EB"
BTN_SECONDARY = "#334155"
BTN_SECONDARY_HOVER = "#475569"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
SEARCH_PLACEHOLDER = "Type a full or partial title"


def load_movies(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load, validate, and clean the movie dataset from data/movies.csv."""
    default_path = Path(__file__).resolve().parent / "data" / "movies.csv"
    path = Path(csv_path) if csv_path is not None else default_path
    if not path.is_file():
        if csv_path is None:
            sync_imdb_dataset(output_path=path)
        else:
            raise FileNotFoundError(f"Movie dataset file not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Movie dataset file not found: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read movie dataset '{path}': {exc}") from exc

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )

    df = df.copy()

    # Clean string fields while treating blank titles as missing.
    df["title"] = df["title"].where(df["title"].notna(), pd.NA)
    df["title"] = df["title"].astype("string").str.strip()
    df.loc[df["title"] == "", "title"] = pd.NA

    df["genre"] = (
        df["genre"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace("", "Unknown")
    )
    df["director"] = (
        df["director"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace("", "Unknown")
    )
    df["language"] = (
        df["language"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .replace("", "Unknown")
    )

    # Convert numeric columns and enforce valid bounds.
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(0)

    df = df.dropna(subset=["title", "year", "rating"])
    df = df.drop_duplicates(subset=["title"], keep="first")

    df["title"] = df["title"].astype(str)
    df["year"] = df["year"].astype(int)
    df["rating"] = df["rating"].clip(0.0, 10.0).astype(float)
    df["votes"] = df["votes"].clip(lower=0).astype(int)

    df = df.reset_index(drop=True)
    if df.empty:
        raise ValueError("Movie dataset contains no valid records after cleaning.")

    return df


def _parse_genres(genre_value: str) -> set[str]:
    """Split a pipe-separated genre string into a normalized set of genres."""
    return {
        token.strip()
        for token in str(genre_value).split("|")
        if token.strip()
    }


def recommend_movies(
    df: pd.DataFrame, selected_title: str, top_n: int = 5
) -> pd.DataFrame:
    """Recommend top_n similar movies using weighted genre, rating, and year scores."""
    if df.empty:
        return df.copy()

    matches = df[df["title"] == selected_title]
    if matches.empty:
        normalized = selected_title.strip().casefold()
        matches = df[df["title"].str.strip().str.casefold() == normalized]
    if matches.empty:
        raise ValueError(f"Selected movie not found: {selected_title}")

    selected_row = matches.iloc[0]
    selected_genres = _parse_genres(selected_row["genre"])
    selected_year = int(selected_row["year"])

    candidates = df[df["title"] != selected_row["title"]].copy()
    if candidates.empty or top_n <= 0:
        candidates["similarity_score"] = pd.Series(dtype=float)
        return candidates.iloc[0:0]

    genre_overlaps = np.array(
        [
            (
                len(selected_genres & cand_genres) / len(selected_genres | cand_genres)
                if (selected_genres | cand_genres)
                else 0.0
            )
            for cand_genres in (_parse_genres(g) for g in candidates["genre"])
        ],
        dtype=float,
    )

    candidate_ratings = candidates["rating"].to_numpy(dtype=float)
    candidate_years = candidates["year"].to_numpy(dtype=float)

    rating_scores = candidate_ratings / 10.0
    year_closeness = np.maximum(0.0, 1.0 - np.abs(selected_year - candidate_years) / 40.0)

    similarity_scores = (
        (0.70 * genre_overlaps)
        + (0.20 * rating_scores)
        + (0.10 * year_closeness)
    )

    candidates["similarity_score"] = similarity_scores
    candidates = candidates.sort_values(
        by=["similarity_score", "rating"],
        ascending=[False, False],
        kind="mergesort",
    )
    return candidates.head(top_n).reset_index(drop=True)


def compute_genre_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-genre movie counts and average ratings."""
    exploded = (
        df.assign(single_genre=df["genre"].str.split("|"))
        .explode("single_genre")
    )
    exploded["single_genre"] = exploded["single_genre"].astype(str).str.strip()
    exploded = exploded[exploded["single_genre"] != ""]

    stats = (
        exploded.groupby("single_genre", as_index=False)
        .agg(count=("title", "count"), avg_rating=("rating", "mean"))
    )
    return stats


def get_dataset_summary(df: pd.DataFrame) -> dict[str, object]:
    """Compute summary metrics displayed in the application header."""
    genre_stats = compute_genre_stats(df)
    highest_idx = df["rating"].idxmax()
    highest_row = df.loc[highest_idx]
    return {
        "total_movies": len(df),
        "avg_rating": float(df["rating"].mean()),
        "unique_genres": int(genre_stats["single_genre"].nunique()),
        "highest_rated_title": f"{highest_row['title']} ({highest_row['rating']:.1f})",
    }


class MovieApp:
    """Dark-themed Tkinter/ttk desktop GUI for movie discovery and analytics."""

    def __init__(self, root: tk.Tk, df: pd.DataFrame) -> None:
        self.root = root
        self.df = df.copy()
        self.filtered_df = self.df.copy()
        self.selected_title: str | None = None
        self.active_chart = "genre"
        self._has_placeholder = True
        self._suppress_search_trace = False
        self._is_syncing = False
        self.canvas: FigureCanvasTkAgg | None = None
        self.figure: Figure | None = None

        self._configure_window()
        self._configure_styles()
        self._build_layout()
        self._populate_movie_list(self.df)
        self._clear_details()
        self._clear_results()
        self.show_chart("genre")

    def _configure_window(self) -> None:
        self.root.title("Movie Recommendation and Rating System")
        self.root.geometry("1260x840")
        self.root.minsize(1040, 700)
        self.root.configure(bg=BG_PRIMARY)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure("App.TFrame", background=BG_PRIMARY)
        style.configure("Card.TFrame", background=BG_CARD)

        style.configure(
            "Dark.Vertical.TScrollbar",
            background=BTN_SECONDARY,
            troughcolor=BG_INPUT,
            bordercolor=BG_CARD,
            arrowcolor=TEXT_PRIMARY,
            relief="flat",
        )
        style.map(
            "Dark.Vertical.TScrollbar",
            background=[("active", BTN_SECONDARY_HOVER)],
        )

        style.configure(
            "Results.Treeview",
            background=BG_INPUT,
            foreground=TEXT_PRIMARY,
            fieldbackground=BG_INPUT,
            borderwidth=0,
            rowheight=26,
            font=("Segoe UI", 9),
        )
        style.map(
            "Results.Treeview",
            background=[("selected", ACCENT_BLUE)],
            foreground=[("selected", TEXT_PRIMARY)],
        )
        style.configure(
            "Results.Treeview.Heading",
            background=BTN_SECONDARY,
            foreground=TEXT_PRIMARY,
            borderwidth=0,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Results.Treeview.Heading",
            background=[("active", BTN_SECONDARY_HOVER)],
        )

    def _create_card(self, parent: tk.Widget, title: str) -> tk.Frame:
        """Create a styled dark card container with a consistent header."""
        card = tk.Frame(
            parent,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=16,
            pady=14,
        )
        header = tk.Label(
            card,
            text=title,
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 12, "bold"),
            anchor="w",
        )
        header.pack(fill="x", pady=(0, 10))
        return card

    def _create_button(
        self,
        parent: tk.Widget,
        text: str,
        command: object,
        primary: bool = False,
        padx: int = 14,
        pady: int = 7,
    ) -> tk.Button:
        """Create a flat modern button with hover state."""
        bg = ACCENT_BLUE if primary else BTN_SECONDARY
        hover_bg = ACCENT_BLUE_HOVER if primary else BTN_SECONDARY_HOVER
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=TEXT_PRIMARY,
            activebackground=hover_bg,
            activeforeground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 9, "bold" if primary else "normal"),
            padx=padx,
            pady=pady,
        )
        btn._default_bg = bg  # type: ignore[attr-defined]
        btn._hover_bg = hover_bg  # type: ignore[attr-defined]
        btn.bind("<Enter>", lambda _e, b=btn: b.configure(bg=b._hover_bg))
        btn.bind("<Leave>", lambda _e, b=btn: b.configure(bg=b._default_bg))
        return btn

    def _build_layout(self) -> None:
        container = tk.Frame(self.root, bg=BG_PRIMARY, padx=18, pady=16)
        container.pack(fill="both", expand=True)

        # Header section
        header_frame = tk.Frame(container, bg=BG_PRIMARY)
        header_frame.pack(fill="x", pady=(0, 14))

        header_top = tk.Frame(header_frame, bg=BG_PRIMARY)
        header_top.pack(fill="x")

        title_block = tk.Frame(header_top, bg=BG_PRIMARY)
        title_block.pack(side="left", fill="x", expand=True)

        tk.Label(
            title_block,
            text="Movie Recommendation & Rating System",
            bg=BG_PRIMARY,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 20, "bold"),
            anchor="w",
        ).pack(fill="x")

        tk.Label(
            title_block,
            text="Search movies, explore ratings, discover similar titles.",
            bg=BG_PRIMARY,
            fg=TEXT_MUTED,
            font=("Segoe UI", 10),
            anchor="w",
        ).pack(fill="x", pady=(2, 8))

        self.sync_button = self._create_button(
            header_top,
            "Sync IMDb Dataset",
            self._on_sync_imdb_click,
            primary=True,
            padx=14,
            pady=8,
        )
        self.sync_button.pack(side="right", anchor="ne", pady=(4, 0))

        summary_bar = tk.Frame(
            header_frame,
            bg=BG_CARD,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=12,
            pady=7,
        )
        summary_bar.pack(fill="x")
        self.summary_label = tk.Label(
            summary_bar,
            text=self._format_summary_text(),
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self.summary_label.pack(fill="x")

        # Main two-column workspace
        body = tk.Frame(container, bg=BG_PRIMARY)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3, minsize=310)
        body.columnconfigure(1, weight=7, minsize=620)
        body.rowconfigure(0, weight=1)

        # Left Panel: Find a movie
        left_card = self._create_card(body, "Find a movie")
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        search_wrapper = tk.Frame(
            left_card,
            bg=BG_INPUT,
            highlightbackground=BORDER_COLOR,
            highlightthickness=1,
            padx=8,
            pady=6,
        )
        search_wrapper.pack(fill="x", pady=(0, 10))

        self.search_var = tk.StringVar()
        self.search_entry = tk.Entry(
            search_wrapper,
            textvariable=self.search_var,
            bg=BG_INPUT,
            fg=TEXT_MUTED,
            insertbackground=TEXT_PRIMARY,
            relief="flat",
            bd=0,
            font=("Segoe UI", 10),
        )
        self.search_entry.pack(fill="x")
        self.search_entry.insert(0, SEARCH_PLACEHOLDER)
        self.search_entry.bind("<FocusIn>", self._on_search_focus_in)
        self.search_entry.bind("<FocusOut>", self._on_search_focus_out)
        self.search_var.trace_add("write", self._on_search_change)

        list_frame = tk.Frame(left_card, bg=BG_INPUT)
        list_frame.pack(fill="both", expand=True)

        self.movie_listbox = tk.Listbox(
            list_frame,
            bg=BG_INPUT,
            fg=TEXT_PRIMARY,
            selectbackground=ACCENT_BLUE,
            selectforeground=TEXT_PRIMARY,
            activestyle="none",
            relief="flat",
            bd=0,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
            exportselection=False,
            font=("Segoe UI", 10),
        )
        list_scroll = ttk.Scrollbar(
            list_frame,
            orient="vertical",
            command=self.movie_listbox.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self.movie_listbox.configure(yscrollcommand=list_scroll.set)
        self.movie_listbox.pack(side="left", fill="both", expand=True)
        list_scroll.pack(side="right", fill="y")
        self.movie_listbox.bind("<<ListboxSelect>>", self._on_movie_select)

        # Right Panel: Stacked Cards
        right_panel = tk.Frame(body, bg=BG_PRIMARY)
        right_panel.grid(row=0, column=1, sticky="nsew")
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=0)
        right_panel.rowconfigure(1, weight=2)
        right_panel.rowconfigure(2, weight=3)

        # Card 1: Movie details & Actions
        details_card = self._create_card(right_panel, "Movie details")
        details_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))

        self.details_placeholder_label = tk.Label(
            details_card,
            text="Select a movie from the list.",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 10),
            anchor="w",
        )
        self.details_placeholder_label.pack(fill="x", pady=(0, 8))

        self.details_grid = tk.Frame(details_card, bg=BG_CARD)
        self.detail_fields: dict[str, tk.Label] = {}
        field_specs = [
            ("Title", 0, 0, 3),
            ("Genre", 1, 0, 1),
            ("Release Year", 1, 1, 1),
            ("Rating (/10)", 2, 0, 1),
            ("Votes", 2, 1, 1),
            ("Director", 3, 0, 1),
            ("Language", 3, 1, 1),
        ]
        self.details_grid.columnconfigure(0, weight=1)
        self.details_grid.columnconfigure(1, weight=1)

        for label_text, row_idx, col_idx, col_span in field_specs:
            cell = tk.Frame(self.details_grid, bg=BG_CARD)
            cell.grid(
                row=row_idx,
                column=col_idx,
                columnspan=col_span,
                sticky="ew",
                padx=(0, 14),
                pady=3,
            )
            tk.Label(
                cell,
                text=f"{label_text}:",
                bg=BG_CARD,
                fg=TEXT_MUTED,
                font=("Segoe UI", 9, "bold"),
                anchor="w",
            ).pack(side="left", padx=(0, 6))
            val_label = tk.Label(
                cell,
                text="",
                bg=BG_CARD,
                fg=TEXT_PRIMARY,
                font=("Segoe UI", 9),
                anchor="w",
            )
            val_label.pack(side="left", fill="x", expand=True)
            self.detail_fields[label_text] = val_label

        action_bar = tk.Frame(details_card, bg=BG_CARD)
        action_bar.pack(fill="x", pady=(10, 0))

        self._create_button(
            action_bar,
            "Recommend similar movies",
            self._on_recommend_click,
            primary=True,
        ).pack(side="left", padx=(0, 8))

        self._create_button(
            action_bar,
            "Show top rated",
            self._on_show_top_rated,
        ).pack(side="left", padx=(0, 8))

        self._create_button(
            action_bar,
            "Clear",
            self._on_clear_click,
        ).pack(side="left")

        # Card 2: Results
        results_card = self._create_card(right_panel, "Results")
        results_card.grid(row=1, column=0, sticky="nsew", pady=(0, 12))

        self.results_status_label = tk.Label(
            results_card,
            text="Select a movie and click 'Recommend similar movies', or click 'Show top rated'.",
            bg=BG_CARD,
            fg=TEXT_MUTED,
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.results_status_label.pack(fill="x", pady=(0, 8))

        tree_frame = tk.Frame(results_card, bg=BG_INPUT)
        tree_frame.pack(fill="both", expand=True)

        columns = ("rank", "title", "year", "genre", "rating", "metric")
        self.results_tree = ttk.Treeview(
            tree_frame,
            columns=columns,
            show="headings",
            style="Results.Treeview",
            height=6,
        )
        self.results_tree.heading("rank", text="#")
        self.results_tree.heading("title", text="Title")
        self.results_tree.heading("year", text="Year")
        self.results_tree.heading("genre", text="Genre")
        self.results_tree.heading("rating", text="Rating")
        self.results_tree.heading("metric", text="Similarity")

        self.results_tree.column("rank", width=36, minwidth=32, anchor="center", stretch=False)
        self.results_tree.column("title", width=250, minwidth=150, anchor="w")
        self.results_tree.column("year", width=60, minwidth=50, anchor="center", stretch=False)
        self.results_tree.column("genre", width=180, minwidth=120, anchor="w")
        self.results_tree.column("rating", width=70, minwidth=60, anchor="center", stretch=False)
        self.results_tree.column("metric", width=95, minwidth=80, anchor="center", stretch=False)

        results_scroll = ttk.Scrollbar(
            tree_frame,
            orient="vertical",
            command=self.results_tree.yview,
            style="Dark.Vertical.TScrollbar",
        )
        self.results_tree.configure(yscrollcommand=results_scroll.set)
        self.results_tree.pack(side="left", fill="both", expand=True)
        results_scroll.pack(side="right", fill="y")
        self.results_tree.bind("<Double-1>", self._on_result_double_click)

        # Card 3: Charts
        charts_card = self._create_card(right_panel, "Charts")
        charts_card.grid(row=2, column=0, sticky="nsew")

        chart_btn_bar = tk.Frame(charts_card, bg=BG_CARD)
        chart_btn_bar.pack(fill="x", pady=(0, 8))

        self.chart_buttons: dict[str, tk.Button] = {}
        chart_specs = [
            ("genre", "Genre chart"),
            ("rating", "Rating chart"),
            ("avg_rating", "Average rating by genre"),
        ]
        for key, label in chart_specs:
            btn = self._create_button(
                chart_btn_bar,
                label,
                lambda k=key: self.show_chart(k),
                padx=12,
                pady=5,
            )
            btn.pack(side="left", padx=(0, 8))
            self.chart_buttons[key] = btn

        self.chart_container = tk.Frame(charts_card, bg=BG_CARD)
        self.chart_container.pack(fill="both", expand=True)

    def _format_summary_text(self) -> str:
        summary = get_dataset_summary(self.df)
        return (
            f"{summary['total_movies']} movies • "
            f"Average rating: {summary['avg_rating']:.2f}/10 • "
            f"Genres: {summary['unique_genres']} • "
            f"Highest: {summary['highest_rated_title']}"
        )

    def _on_sync_imdb_click(self) -> None:
        if self._is_syncing:
            return
        self._is_syncing = True
        self.sync_button.configure(state="disabled", text="Syncing IMDb...")
        self.summary_label.configure(
            text="Syncing latest movies from official IMDb datasets (datasets.imdbws.com)..."
        )

        def _progress(msg: str) -> None:
            self.root.after(0, lambda m=msg: self._safe_set_summary(m))

        def _worker() -> None:
            try:
                sync_imdb_dataset(progress_callback=_progress)
                updated_df = load_movies()
            except Exception as exc:
                self.root.after(0, lambda err=exc: self._on_sync_error(err))
                return
            self.root.after(0, lambda d=updated_df: self._on_sync_complete(d))

        threading.Thread(target=_worker, daemon=True).start()

    def _safe_set_summary(self, text: str) -> None:
        if self.root.winfo_exists():
            self.summary_label.configure(text=text)

    def _on_sync_complete(self, updated_df: pd.DataFrame) -> None:
        if not self.root.winfo_exists():
            return
        self._is_syncing = False
        self.df = updated_df
        self.sync_button.configure(state="normal", text="Sync IMDb Dataset")
        self.summary_label.configure(text=self._format_summary_text())

        if self._has_placeholder:
            self._populate_movie_list(self.df)
        else:
            self._on_search_change()

        if self.selected_title is not None:
            match = self.df[self.df["title"] == self.selected_title]
            if not match.empty:
                self._display_movie_details(match.iloc[0])
            else:
                self._clear_details()

        self.show_chart(self.active_chart)
        messagebox.showinfo(
            "IMDb Sync Complete",
            f"Successfully synced {len(self.df):,} movies from IMDb datasets.",
            parent=self.root,
        )

    def _on_sync_error(self, exc: Exception) -> None:
        if not self.root.winfo_exists():
            return
        self._is_syncing = False
        self.sync_button.configure(state="normal", text="Sync IMDb Dataset")
        self.summary_label.configure(text=self._format_summary_text())
        messagebox.showerror(
            "IMDb Sync Failed",
            f"Could not refresh IMDb dataset:\n\n{exc}",
            parent=self.root,
        )

    # Search and selection handlers
    def _on_search_focus_in(self, _event: tk.Event) -> None:
        if self._has_placeholder:
            self._suppress_search_trace = True
            self.search_entry.delete(0, tk.END)
            self.search_entry.configure(fg=TEXT_PRIMARY)
            self._has_placeholder = False
            self._suppress_search_trace = False

    def _on_search_focus_out(self, _event: tk.Event) -> None:
        if not self.search_entry.get().strip():
            self._suppress_search_trace = True
            self.search_entry.delete(0, tk.END)
            self.search_entry.insert(0, SEARCH_PLACEHOLDER)
            self.search_entry.configure(fg=TEXT_MUTED)
            self._has_placeholder = True
            self._suppress_search_trace = False

    def _on_search_change(self, *_args: object) -> None:
        if self._suppress_search_trace or self._has_placeholder:
            return
        query = self.search_var.get().strip().casefold()
        if not query:
            self._populate_movie_list(self.df)
            return

        mask = self.df["title"].str.casefold().str.contains(query, regex=False)
        self._populate_movie_list(self.df[mask])

    def _populate_movie_list(self, subset: pd.DataFrame) -> None:
        self.filtered_df = subset.reset_index(drop=True)
        self.movie_listbox.delete(0, tk.END)

        if self.filtered_df.empty:
            self.movie_listbox.insert(tk.END, "No movie found")
            self.movie_listbox.configure(fg=TEXT_MUTED)
            return

        self.movie_listbox.configure(fg=TEXT_PRIMARY)
        for _, row in self.filtered_df.iterrows():
            self.movie_listbox.insert(tk.END, f"{row['title']} ({row['year']})")

        if self.selected_title is not None:
            matched_indices = self.filtered_df.index[
                self.filtered_df["title"] == self.selected_title
            ].tolist()
            if matched_indices:
                idx = matched_indices[0]
                self.movie_listbox.selection_set(idx)
                self.movie_listbox.see(idx)

    def _on_movie_select(self, _event: tk.Event) -> None:
        selection = self.movie_listbox.curselection()
        if not selection or self.filtered_df.empty:
            return
        idx = selection[0]
        if idx >= len(self.filtered_df):
            return
        row = self.filtered_df.iloc[idx]
        self._display_movie_details(row)

    def _display_movie_details(self, row: pd.Series) -> None:
        self.selected_title = str(row["title"])
        self.details_placeholder_label.pack_forget()
        self.details_grid.pack(fill="x", before=self.details_grid.master.winfo_children()[-1])

        self.detail_fields["Title"].configure(text=str(row["title"]))
        self.detail_fields["Genre"].configure(text=str(row["genre"]).replace("|", ", "))
        self.detail_fields["Release Year"].configure(text=str(row["year"]))
        self.detail_fields["Rating (/10)"].configure(text=f"{float(row['rating']):.1f} / 10")
        self.detail_fields["Votes"].configure(text=f"{int(row['votes']):,}")
        self.detail_fields["Director"].configure(text=str(row["director"]))
        self.detail_fields["Language"].configure(text=str(row["language"]))

    def _clear_details(self) -> None:
        self.selected_title = None
        self.details_grid.pack_forget()
        if not self.details_placeholder_label.winfo_ismapped():
            action_bar = self.details_grid.master.winfo_children()[-1]
            self.details_placeholder_label.pack(fill="x", pady=(0, 8), before=action_bar)

    def _clear_results(self) -> None:
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
        self.results_tree.heading("metric", text="Similarity")
        self.results_status_label.configure(
            text="Select a movie and click 'Recommend similar movies', or click 'Show top rated'."
        )

    # Action button handlers
    def _on_recommend_click(self) -> None:
        if not self.selected_title:
            messagebox.showwarning(
                "No Movie Selected",
                "Please select a movie from the list before requesting recommendations.",
            )
            return

        recs = recommend_movies(self.df, self.selected_title, top_n=5)
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)

        self.results_tree.heading("metric", text="Similarity")
        self.results_status_label.configure(
            text=f"Top {len(recs)} movies similar to '{self.selected_title}':"
        )

        for rank, (_, row) in enumerate(recs.iterrows(), start=1):
            self.results_tree.insert(
                "",
                tk.END,
                values=(
                    rank,
                    row["title"],
                    int(row["year"]),
                    str(row["genre"]).replace("|", ", "),
                    f"{float(row['rating']):.1f}/10",
                    f"{float(row['similarity_score']) * 100:.1f}%",
                ),
            )

    def _on_show_top_rated(self) -> None:
        top_df = (
            self.df.sort_values(
                by=["rating", "votes"],
                ascending=[False, False],
                kind="mergesort",
            )
            .head(10)
            .reset_index(drop=True)
        )

        for item in self.results_tree.get_children():
            self.results_tree.delete(item)

        self.results_tree.heading("metric", text="Votes")
        self.results_status_label.configure(
            text="Top 10 highest-rated movies (sorted by rating and votes):"
        )

        for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
            self.results_tree.insert(
                "",
                tk.END,
                values=(
                    rank,
                    row["title"],
                    int(row["year"]),
                    str(row["genre"]).replace("|", ", "),
                    f"{float(row['rating']):.1f}/10",
                    f"{int(row['votes']):,}",
                ),
            )

    def _on_clear_click(self) -> None:
        self._suppress_search_trace = True
        self.search_entry.delete(0, tk.END)
        self.search_entry.insert(0, SEARCH_PLACEHOLDER)
        self.search_entry.configure(fg=TEXT_MUTED)
        self._has_placeholder = True
        self._suppress_search_trace = False

        self.selected_title = None
        self.movie_listbox.selection_clear(0, tk.END)
        self._populate_movie_list(self.df)
        self._clear_details()
        self._clear_results()

    def _on_result_double_click(self, _event: tk.Event) -> None:
        selected = self.results_tree.selection()
        if not selected:
            return
        values = self.results_tree.item(selected[0], "values")
        if len(values) < 2:
            return
        title = str(values[1])
        match = self.df[self.df["title"] == title]
        if match.empty:
            return

        self._display_movie_details(match.iloc[0])
        matched_indices = self.filtered_df.index[
            self.filtered_df["title"] == title
        ].tolist()
        if matched_indices:
            idx = matched_indices[0]
            self.movie_listbox.selection_clear(0, tk.END)
            self.movie_listbox.selection_set(idx)
            self.movie_listbox.see(idx)

    # Chart rendering
    def _update_chart_button_styles(self, active_key: str) -> None:
        for key, btn in self.chart_buttons.items():
            if key == active_key:
                btn._default_bg = ACCENT_BLUE  # type: ignore[attr-defined]
                btn._hover_bg = ACCENT_BLUE_HOVER  # type: ignore[attr-defined]
                btn.configure(bg=ACCENT_BLUE, font=("Segoe UI", 9, "bold"))
            else:
                btn._default_bg = BTN_SECONDARY  # type: ignore[attr-defined]
                btn._hover_bg = BTN_SECONDARY_HOVER  # type: ignore[attr-defined]
                btn.configure(bg=BTN_SECONDARY, font=("Segoe UI", 9, "normal"))

    def show_chart(self, chart_type: str) -> None:
        """Render the requested Matplotlib chart inside the Charts panel."""
        normalized_map = {
            "genre": "genre",
            "genre chart": "genre",
            "rating": "rating",
            "rating chart": "rating",
            "avg_rating": "avg_rating",
            "average rating by genre": "avg_rating",
        }
        key = normalized_map.get(chart_type.strip().lower())
        if key is None:
            raise ValueError(f"Unsupported chart type: {chart_type}")

        self.active_chart = key
        self._update_chart_button_styles(key)

        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.canvas = None
        if self.figure is not None:
            self.figure.clear()

        fig = Figure(figsize=(7.2, 3.2), dpi=100, facecolor=BG_CARD)
        ax = fig.add_subplot(111)
        ax.set_facecolor(BG_INPUT)

        if key == "genre":
            stats = compute_genre_stats(self.df).sort_values("count", ascending=True)
            bars = ax.barh(
                stats["single_genre"],
                stats["count"],
                color=ACCENT_BLUE,
                edgecolor="none",
                height=0.72,
            )
            ax.set_title("Movies per Genre", color=TEXT_PRIMARY, fontsize=11, fontweight="bold", pad=10)
            ax.set_xlabel("Movie Count", color=TEXT_MUTED, fontsize=9)
            ax.tick_params(axis="x", colors=TEXT_MUTED, labelsize=8)
            ax.tick_params(axis="y", colors=TEXT_PRIMARY, labelsize=8)
            ax.grid(axis="x", color=BORDER_COLOR, linestyle="--", linewidth=0.6, alpha=0.6)
            ax.set_axisbelow(True)
            max_count = int(stats["count"].max()) if not stats.empty else 1
            ax.set_xlim(0, max_count * 1.14)
            for bar in bars:
                width = bar.get_width()
                ax.text(
                    width + max_count * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    f"{int(width)}",
                    va="center",
                    ha="left",
                    color=TEXT_MUTED,
                    fontsize=7.5,
                )

        elif key == "rating":
            ratings = self.df["rating"].to_numpy(dtype=float)
            min_r = float(np.floor(ratings.min() * 5) / 5)
            max_r = float(np.ceil(ratings.max() * 5) / 5)
            bins = np.linspace(min_r, max(max_r, min_r + 0.4), 9)
            counts, edges, patches = ax.hist(
                ratings,
                bins=bins,
                color=ACCENT_BLUE,
                edgecolor=BG_CARD,
                linewidth=1.1,
            )
            ax.set_title(
                "Distribution of Movie Ratings",
                color=TEXT_PRIMARY,
                fontsize=11,
                fontweight="bold",
                pad=10,
            )
            ax.set_xlabel("Rating (/10)", color=TEXT_MUTED, fontsize=9)
            ax.set_ylabel("Number of Movies", color=TEXT_MUTED, fontsize=9)
            ax.set_xticks(np.round(edges, 2))
            ax.tick_params(axis="x", colors=TEXT_MUTED, labelsize=8)
            ax.tick_params(axis="y", colors=TEXT_MUTED, labelsize=8)
            ax.grid(axis="y", color=BORDER_COLOR, linestyle="--", linewidth=0.6, alpha=0.6)
            ax.set_axisbelow(True)
            max_c = float(counts.max()) if len(counts) else 1.0
            ax.set_ylim(0, max_c * 1.18)
            for count, patch in zip(counts, patches):
                if count > 0:
                    ax.text(
                        patch.get_x() + patch.get_width() / 2,
                        count + max_c * 0.025,
                        f"{int(count)}",
                        ha="center",
                        va="bottom",
                        color=TEXT_MUTED,
                        fontsize=8,
                    )

        else:  # avg_rating
            stats = compute_genre_stats(self.df).sort_values(
                by=["avg_rating", "count"],
                ascending=[False, False],
            )
            bars = ax.bar(
                stats["single_genre"],
                stats["avg_rating"],
                color="#38BDF8",
                edgecolor="none",
                width=0.68,
            )
            ax.set_title(
                "Average Rating by Genre (Descending)",
                color=TEXT_PRIMARY,
                fontsize=11,
                fontweight="bold",
                pad=10,
            )
            ax.set_ylabel("Average Rating (/10)", color=TEXT_MUTED, fontsize=9)
            ax.tick_params(axis="x", colors=TEXT_PRIMARY, labelsize=7.5, labelrotation=35)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")
            ax.tick_params(axis="y", colors=TEXT_MUTED, labelsize=8)
            ax.grid(axis="y", color=BORDER_COLOR, linestyle="--", linewidth=0.6, alpha=0.6)
            ax.set_axisbelow(True)
            min_avg = float(stats["avg_rating"].min()) if not stats.empty else 0.0
            max_avg = float(stats["avg_rating"].max()) if not stats.empty else 10.0
            ax.set_ylim(max(0.0, min_avg - 0.5), min(10.0, max_avg + 0.35))
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.04,
                    f"{height:.2f}",
                    ha="center",
                    va="bottom",
                    color=TEXT_MUTED,
                    fontsize=7,
                )

        for spine_name in ("top", "right"):
            ax.spines[spine_name].set_visible(False)
        for spine_name in ("bottom", "left"):
            ax.spines[spine_name].set_color(BORDER_COLOR)

        fig.tight_layout(pad=1.2)
        self.figure = fig
        self.canvas = FigureCanvasTkAgg(fig, master=self.chart_container)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)


def main() -> None:
    """Application entry point with startup error handling."""
    root = tk.Tk()
    root.withdraw()
    try:
        df = load_movies()
        root.deiconify()
        MovieApp(root, df)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror(
            "Startup Error",
            f"Unable to start Movie Recommendation and Rating System:\n\n{exc}",
            parent=root,
        )
        root.destroy()
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
