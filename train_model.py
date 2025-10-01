#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline

def load_and_prepare():
    # --- Load utterances ---
    file_path = "alito_kagan_utterances.jsonl"
    rows = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            speaker = data.get("speaker")
            text = data.get("text")
            case_id = data.get("meta", {}).get("case_id")
            if speaker and text and case_id:
                rows.append({
                    "speaker": speaker,
                    "text": text.strip(),
                    "case_id": case_id
                })

    df_argue = pd.DataFrame(rows)

    # Map justices
    justice_map = {
        "j__samuel_a_alito_jr": 112,
        "j__elena_kagan": 114
    }
    df_argue = df_argue[df_argue["speaker"].isin(justice_map.keys())].copy()
    df_argue["justice"] = df_argue["speaker"].map(justice_map)
    df_argue["year"] = df_argue["case_id"].str.split("_").str[0].astype(int)
    valid_years = {2014, 2015, 2016, 2017, 2019}
    df_argue = df_argue[df_argue["year"].isin(valid_years)]
    df_argue["docket"] = df_argue["case_id"].str.replace(r"^\d{4}_", "", regex=True)
    df_argue = df_argue.dropna(subset=["text"])
    df_argue = df_argue[df_argue["text"].str.len() > 5]
    df_argue["row_id"] = range(len(df_argue))

    # --- Load voting data ---
    df_votes = pd.read_excel("2016_2021_justice_112_114.xlsx")
    df_votes = df_votes[df_votes["justice"].isin([112, 114])]
    df_votes = df_votes[df_votes["term"].isin(valid_years)]
    df_votes["docket"] = df_votes["docket"].astype(str).str.strip()

    # --- Join utterances with votes ---
    df_joined = pd.merge(
        df_argue[["docket", "justice"]],
        df_votes[["docket", "justice", "majority"]],
        on=["docket", "justice"],
        how="inner"
    )
    df_argue_labeled = df_argue.merge(df_joined, on=["docket", "justice"], how="inner")
    df_argue_labeled["majority"] = df_argue_labeled["majority"].replace({1: 0, 2: 1})

    return df_argue_labeled

def split_by_justice(df, X):
    # Alito
    df_alito = df[df["justice"] == 112].dropna(subset=["majority"])
    X_alito = X[df_alito["row_id"].values]
    y_alito = df_alito["majority"]

    # Kagan
    df_kagan = df[df["justice"] == 114].dropna(subset=["majority"])
    X_kagan = X[df_kagan["row_id"].values]
    y_kagan = df_kagan["majority"]

    return (X_alito, y_alito), (X_kagan, y_kagan)


def train_models(X, y, justice_name):
    # Train MNB
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    mnb = MultinomialNB()
    mnb.fit(X_train, y_train)
    print(f"\n=== {justice_name} MNB ===")
    print(classification_report(y_test, mnb.predict(X_test)))

    # Train LR
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_train, y_train)
    print(f"\n=== {justice_name} LR ===")
    print(classification_report(y_test, lr.predict(X_test)))

    return mnb, lr

def main():
    df = load_and_prepare()
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform(df["text"])

    (X_alito, y_alito), (X_kagan, y_kagan) = split_by_justice(df, X)

    mnb_alito, lr_alito = train_models(X_alito, y_alito, "Alito")
    mnb_kagan, lr_kagan = train_models(X_kagan, y_kagan, "Kagan")

    # Build pipelines with vectorizer + model
    # Important: reuse the SAME vectorizer for all pipelines
    models = {
        "mnb_alito.pkl": Pipeline([("tfidf", vectorizer), ("clf", mnb_alito)]),
        "lr_alito.pkl":  Pipeline([("tfidf", vectorizer), ("clf", lr_alito)]),
        "mnb_kagan.pkl": Pipeline([("tfidf", vectorizer), ("clf", mnb_kagan)]),
        "lr_kagan.pkl":  Pipeline([("tfidf", vectorizer), ("clf", lr_kagan)]),
    }

    for filename, model in models.items():
        with open(filename, "wb") as f:
            pickle.dump(model, f)

    print("✅ Models pickled successfully.")

if __name__ == "__main__":
    main()
