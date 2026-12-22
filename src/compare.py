import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


def matrices(books, training, testing):
    shape = (max(training.user_id.max(), testing.user_id.max()), len(books))
    if not np.array_equal(books.index, np.arange(1, len(books)+1)):
        raise ValueError("شناسه‌های کتاب باید مطابق نسخه اصلی گودبوکس از یک تا ده هزار باشند.")

    # اندیس سطر و ستون از صفر شروع می‌شود و شناسه‌ها از یک.
    def matrix(rows):
        return csr_matrix((rows.rating.to_numpy(dtype=np.float32),
                           (rows.user_id - 1, rows.book_id - 1)), shape=shape)

    train, test = matrix(training), matrix(testing)
    assert train.nnz + test.nnz == len(training) + len(testing)
    assert train.multiply(test).nnz == 0
    return train, test


def compare(train, test):
    likes = (train >= 4).astype(np.float32)
    count = train.getnnz(axis=0)
    eligible = np.flatnonzero((train.getnnz(axis=1) >= 10) & ((test >= 4).getnnz(axis=1) > 0))
    users = np.random.default_rng(42).choice(eligible, 1500, replace=False)
    rows = []
    # محاسبه دسته‌ای جلوی ساخت ماتریس بزرگ شباهت همه کاربران را می‌گیرد.
    for start in range(0, len(users), 30):
        batch = users[start:start + 30]
        sim = cosine_similarity(likes[batch], likes)
        # رأی خود کاربر در پیشنهادها وزن ندارد.
        sim[np.arange(len(batch)), batch] = -np.inf
        nearest = np.argsort(-sim, axis=1, kind="stable")[:, :50]
        weights = np.take_along_axis(sim, nearest, axis=1)
        votes = csr_matrix((weights.ravel(), (np.repeat(np.arange(len(batch)), 50),
                            nearest.ravel())), shape=sim.shape)
        # برای هر کتاب وزن همسایه‌هایی را جمع می‌کنیم که کتاب را دوست داشتند.
        scores = (votes @ likes).toarray()
        for i, user in enumerate(batch):
            seen = train[user].indices
            actual = test[user].toarray().ravel()
            relevant = np.flatnonzero(actual >= 4)
            valid = count > 0
            valid[seen] = False
            for method, score in [("Popularity", count), ("CF", scores[i])]:
                # در تساوی، اول محبوبیت و بعد شناسه کوچک‌تر ملاک است.
                order = np.lexsort((np.arange(len(count)), -count, -score))
                top = order[valid[order]][:5]
                assert len(np.unique(top)) == 5 and not np.intersect1d(top, seen).size
                rows.append(dict(run=start // 300 + 1, method=method, top=top,
                                 ratings=actual[top], relevant=relevant, history=len(seen)))
    return pd.DataFrame(rows), count


def evaluate(rows, count):
    results = []
    for (run, method), group in rows.groupby(["run", "method"]):
        # برای یادآوری، مخرج کسر برای هر کاربر جدا حساب می‌شود.
        hits = np.array([(r >= 4).sum() for r in group.ratings])
        ids = np.concatenate(group.top.values)
        results.append([run, method, hits.sum(), hits.mean()/5,
                        (hits / group.relevant.map(len).to_numpy()).mean(),
                        len(np.unique(ids)) / (count > 0).sum(), count[ids].mean()])
    return pd.DataFrame(results, columns=["run", "method", "hits", "precision", "recall",
                                          "coverage", "mean_count"])
