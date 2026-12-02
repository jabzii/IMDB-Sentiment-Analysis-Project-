# IMDb Movie Reviews — Data Loading, Quality Audit & EDA

A Python / Google Colab notebook workflow for downloading, loading, auditing, and exploring the official **Stanford IMDb Large Movie Review Dataset** (`aclImdb_v1`) as a foundation for sentiment classification and sequence modeling (such as LSTM)[cite: 1].

## Overview

This notebook sets up a 50,000-review dataset in a Pandas `DataFrame` while preserving the original `train` and `test` splits to prevent data leakage during downstream modeling[cite: 1]. It covers environment setup, dataset acquisition and extraction, data quality inspection, text length feature engineering, and initial exploratory data analysis (EDA)[cite: 1].

## Dataset

* **Source:** Stanford AI IMDb Sentiment Dataset (`https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz`)[cite: 1]
* **Total Reviews:** 50,000 labeled reviews (`25,000` train / `25,000` test)[cite: 1]
* **Class Balance:** 50% positive (`pos`) and 50% negative (`neg`) overall, and 50/50 within both the `train` and `test` splits (`12,500` each)[cite: 1]
* **Initial Columns:** `review`, `sentiment`, `split`[cite: 1]
* **Engineered Columns:** `character_count`, `word_count`[cite: 1]

## Pipeline & Key Findings

1. **Setup & Dataset Acquisition**
   * Imports `pandas`, `numpy`, `matplotlib`, `seaborn`, `urllib.request`, `tarfile`, `os`, and `glob`[cite: 1].
   * Downloads `aclImdb_v1.tar.gz` to `/content/aclImdb_v1.tar.gz` and extracts it into `/content/imdb_data`[cite: 1].
   * Reads `.txt` reviews from `train/pos`, `train/neg`, `test/pos`, and `test/neg` into a single `DataFrame` (`50,000` rows × `3` initial columns)[cite: 1].

2. **Data Quality & Integrity Audit**
   * **Missing / Empty Values:** `0` missing values across all columns and `0` empty reviews[cite: 1].
   * **Duplicates:** `295` exact duplicate rows and `418` duplicate `review` entries (`824` total records involved when keeping all occurrences), with `123` reviews appearing in both `train` and `test` splits[cite: 1].
   * **Label Consistency:** `0` reviews have conflicting `sentiment` labels across duplicate occurrences[cite: 1].
   * **Short Reviews:** `1` review has fewer than 5 words (`4` words minimum overall)[cite: 1].

3. **Text Length & Exploratory Data Analysis**
   * Computes `character_count` (mean: `1309.43`, median: `970.0`, min: `32`, max: `13704`) and `word_count` (mean: `231.16`, median: `173.0`, min: `4`, max: `2470`)[cite: 1].
   * Compares length statistics across `sentiment` (`pos` vs. `neg`) and `split` (`train` vs. `test`)[cite: 1].
   * Visualizes overall sentiment counts, sentiment distribution across train/test splits, and a histogram with KDE of review word counts[cite: 1].

## Requirements & Usage

* **Environment:** Python 3 (configured for Google Colab using `/content/...` paths)[cite: 1]
* **Packages:** `pandas`, `numpy`, `matplotlib`, `seaborn`[cite: 1]

Run the cells sequentially from top to bottom to download and extract the dataset, inspect data quality and text length distributions, and generate the EDA plots[cite: 1].

## Next Steps

* Decide how to handle duplicate and cross-split duplicate reviews before model training[cite: 1].
* Clean HTML tags (such as `<br />` visible in sample reviews) and preprocess/tokenize text for sentiment modeling[cite: 1].
* Build and evaluate classification or sequence models (e.g., LSTM) using the preserved train/test split[cite: 1].
