import numpy as np
import pandas as pd


def analyze(rows, count, books):
    # تعداد رأی از بخش آموزش به دست آمده است.
    popular = np.argsort(-count, kind="stable")[:100]
    summary, examples = [], []
    for method, group in rows.groupby("method"):
        top = np.concatenate(group.top.values)
        stars = np.concatenate(group.ratings.values)
        liked = np.concatenate(group.relevant.values)
        missed = np.concatenate([np.setdiff1d(r.relevant, r.top) for r in group.itertuples()])
        summary.append([method, sum(stars >= 4), sum((stars > 0) & (stars <= 2)),
                        sum(stars == 3), sum(stars == 0), len(missed),
                        np.isin(top, popular).mean(), np.isin(liked, popular).mean(),
                        np.isin(missed, popular).mean()])
        for name, ids in [("low", top[(stars > 0) & (stars <= 2)]),
                          ("neutral", top[stars == 3]), ("missed", missed)]:
            for book, n in pd.Series(ids).value_counts().head(2).items():
                examples.append([method, name, books.at[book + 1, "title"], n, count[book]])
    return (pd.DataFrame(summary, columns=["method", "hit", "low", "neutral", "unknown",
                                           "missed", "top100", "liked100", "missed100"]),
            pd.DataFrame(examples, columns=["method", "type", "title", "cases", "train_count"]))
