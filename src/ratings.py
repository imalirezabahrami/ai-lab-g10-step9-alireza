import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from .recommender import UserBasedRecommender


def baseline(train, test):
    model = DummyRegressor(strategy="mean")
    model.fit(train[["book_id"]], train.rating)
    prediction = model.predict(test[["book_id"]])
    errors = prediction - test.rating.to_numpy()
    return prediction[0], np.mean(errors ** 2), np.mean(np.abs(errors))


def rating_runs(train, test, seeds=range(42, 47)):
    counts = train.groupby("user_id").size()
    eligible = counts[(counts >= 10) & counts.index.isin(test.user_id)].index.to_numpy()
    results = []
    for seed in seeds:
        # تقسیم داده ثابت است و فقط کاربران نمونه عوض می‌شوند.
        users = np.sort(np.random.default_rng(seed).choice(eligible, 2500, replace=False))
        training = train[train.user_id.isin(users)]
        testing = test[test.user_id.isin(users)]
        model = UserBasedRecommender(n_neighbors=5).fit(training, users)
        actual = testing.rating.to_numpy()
        predictions = {
            "Global mean": np.full(len(actual), model.global_mean),
            "Book mean": testing.book_id.map(model.book_means).fillna(model.global_mean).to_numpy(),
            "CF (5)": np.array([model.predict(u, b) for u, b in
                               testing[["user_id", "book_id"]].itertuples(index=False, name=None)])
        }
        for name, predicted in predictions.items():
            error = predicted - actual
            results.append([seed, name, len(actual), np.sqrt(np.mean(error**2)), np.abs(error).mean()])
    return pd.DataFrame(results, columns=["seed", "method", "test_rows", "RMSE", "MAE"])
