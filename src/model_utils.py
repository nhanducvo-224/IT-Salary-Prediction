import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class SeniorityExpImputer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.group_medians_ = X.groupby("seniority")["exp_years"].median().to_dict()
        self.global_median_ = float(X["exp_years"].median())
        return self

    def transform(self, X):
        X_out = X.copy()
        missing_mask = X_out["exp_years"].isna()
        if missing_mask.any():
            mapped = X_out.loc[missing_mask, "seniority"].map(self.group_medians_)
            X_out.loc[missing_mask, "exp_years"] = mapped.fillna(self.global_median_)
        return X_out


def inv_sqrt(z):
    return np.square(np.maximum(z, 0.0))