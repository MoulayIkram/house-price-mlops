from sklearn.model_selection import KFold, train_test_split

from src import config


def split_data(df, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE):
    """Split into train / validation sets. Returns X_train, X_val, y_train, y_val."""
    if config.TARGET not in df.columns:
        raise ValueError(f"Target column '{config.TARGET}' not found.")

    X = df.drop(columns=[config.TARGET, config.ID_COLUMN], errors="ignore")
    y = df[config.TARGET]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_cv(n_splits=config.CV_FOLDS, random_state=config.RANDOM_STATE):
    """Cross-validation splitter shared by every model."""
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
