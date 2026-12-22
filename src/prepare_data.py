from urllib.request import urlretrieve
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RANDOM_STATE = 42


def check_columns(data, required, file_name):
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            f"ستون‌های لازم در فایل {file_name} پیدا نشدند: {', '.join(missing)}"
        )


def clean_books():
    file_path = RAW_DIR / "books.csv"
    if not file_path.exists():
        raise FileNotFoundError(
            "فایل books.csv در پوشه data/raw پیدا نشد."
        )

    books = pd.read_csv(file_path, low_memory=False)
    check_columns(books, ["book_id", "title"], "books.csv")

    books["book_id"] = pd.to_numeric(books["book_id"], errors="coerce")
    books = books.dropna(subset=["book_id"]).copy()
    books = books[books.book_id.between(1, 10000) & (books.book_id % 1 == 0)].copy()
    books["book_id"] = books["book_id"].astype("int32")
    books = books.drop_duplicates(subset=["book_id"], keep="first")

    if "original_title" in books.columns:
        original_title = books["original_title"].astype("string").str.strip()
    else:
        original_title = pd.Series(pd.NA, index=books.index, dtype="string")

    books["title"] = books["title"].astype("string").str.strip()
    books["title"] = books["title"].replace("", pd.NA)
    books["title"] = books["title"].fillna(original_title)
    books["title"] = books["title"].fillna("عنوان نامشخص")

    if "authors" in books.columns:
        books["authors"] = books["authors"].astype("string").str.strip()
        books["authors"] = books["authors"].replace("", pd.NA)
        books["authors"] = books["authors"].fillna("نویسنده نامشخص")

    for column in ["average_rating", "original_publication_year"]:
        if column in books.columns:
            books[column] = pd.to_numeric(books[column], errors="coerce")

    return books.reset_index(drop=True)


def clean_ratings(books):
    file_path = RAW_DIR / "ratings.csv"
    if not file_path.exists():
        raise FileNotFoundError(
            "فایل ratings.csv در پوشه data/raw پیدا نشد."
        )

    ratings = pd.read_csv(file_path, low_memory=False)
    check_columns(ratings, ["user_id", "book_id", "rating"], "ratings.csv")

    original_count = len(ratings)

    for column in ["user_id", "book_id", "rating"]:
        ratings[column] = pd.to_numeric(ratings[column], errors="coerce")

    ratings = ratings.dropna(subset=["user_id", "book_id", "rating"]).copy()
    ratings = ratings[
        ratings.rating.isin([1, 2, 3, 4, 5])
        & ratings.user_id.between(1, 53424) & (ratings.user_id % 1 == 0)
        & ratings.book_id.between(1, 10000) & (ratings.book_id % 1 == 0)
    ].copy()
    invalid_count = original_count - len(ratings)

    ratings["user_id"] = ratings["user_id"].astype("int32")
    ratings["book_id"] = ratings["book_id"].astype("int32")
    ratings["rating"] = ratings["rating"].astype("int8")

    # از هر جفت کاربر و کتاب فقط اولین رأی معتبر را نگه می‌داریم.
    before_duplicates = len(ratings)
    ratings = ratings.drop_duplicates(
        subset=["user_id", "book_id"],
        keep="first"
    )
    duplicate_count = before_duplicates - len(ratings)

    valid_book_ids = set(books["book_id"])
    before_book_filter = len(ratings)
    ratings = ratings[ratings["book_id"].isin(valid_book_ids)].copy()

    removed_count = original_count - len(ratings)

    return ratings.reset_index(drop=True), {
        "original": original_count,
        "invalid": invalid_count,
        "duplicates": duplicate_count,
        "unknown_books": before_book_filter - len(ratings),
        "removed_total": removed_count
    }


def split_by_user(ratings):
    shuffled = ratings.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    group_sizes = shuffled.groupby("user_id")["book_id"].transform("size")
    test_sizes = (group_sizes * 0.2).round().astype("int32")
    test_sizes = pd.Series(
        np.minimum(
            np.maximum(test_sizes, 1),
            group_sizes - 1
        ),
        index=shuffled.index
    )
    test_sizes = test_sizes.where(group_sizes > 1, 0)

    # برای کاربری که فقط یک امتیاز دارد چیزی برای آزمون کنار نمی‌گذاریم.
    positions = shuffled.groupby("user_id").cumcount()
    test_mask = positions < test_sizes

    train = shuffled.loc[~test_mask].copy()
    test = shuffled.loc[test_mask].copy()

    return train, test



def load_data():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in ["ratings.csv", "books.csv"]:
        path = RAW_DIR / name
        if not path.exists():
            temp = path.with_suffix(".part")
            urlretrieve("https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/" + name, temp)
            temp.replace(path)
    books = clean_books()
    ratings, report = clean_ratings(books)
    train, test = split_by_user(ratings)
    return books.set_index("book_id").sort_index(), train, test, report
