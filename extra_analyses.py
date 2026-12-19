"""Extra analyses for the report "PLS vs PCR" (run from the root of the repository: python extra_analyses.py).
1) Best single predictor vs first PLS component (Section 6).
2) Why PCR needs 7-8 components: the principal components most related to y (Section 5).
3) Ridge and lasso benchmarks on the report's train/test split (Tables 1 and 3)."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.linalg import inv, svd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

DATA = Path("datas")
SEED, N_FOLDS = 0, 5

names = [m.group(1) for line in (DATA / "communities.names").read_text(errors="ignore").splitlines()
         if (m := re.match(r"@attribute\s+(\S+)", line))]
df = pd.read_csv(DATA / "communities.data", header=None, na_values="?")
df.columns = names
ID_COLS = ["state", "county", "community", "communityname", "fold"]
TARGET = "ViolentCrimesPerPop"
groups = df["state"].to_numpy()
Y = df[TARGET]
X_all = df.drop(columns=ID_COLS + [TARGET])
lemas = X_all.columns[X_all.isna().mean() > 0.5]
X = X_all.drop(columns=lemas)
FEATURES = X.columns.tolist()
X_raw = X.to_numpy(float)
y_raw = Y.to_numpy(float)
n, p = X_raw.shape


def prep(X_fit, X_new):
    med = np.nanmedian(X_fit, axis=0)
    X_fit = np.where(np.isnan(X_fit), med, X_fit)
    X_new = np.where(np.isnan(X_new), med, X_new)
    m, s = X_fit.mean(0), X_fit.std(0)
    s[s == 0] = 1.0
    return (X_fit - m) / s, (X_new - m) / s


def predictions_all_k(path_fn, X_fit, y_fit, X_new, K):
    Xs_fit, Xs_new = prep(X_fit, X_new)
    y_mean = y_fit.mean()
    B = path_fn(Xs_fit, y_fit - y_mean, K)
    return y_mean + Xs_new @ B


def pcr_path(Xs, yc, K):
    U, d, V_t = svd(Xs, full_matrices=False)
    gamma = (U.T @ yc) / d
    return np.cumsum(V_t[:K].T * gamma[:K], axis=1)


def pls_path(Xs, yc, K, return_details=False):
    n_, p_ = Xs.shape
    Xh, yh = Xs.copy(), yc.copy()
    W, P, Z, dd = np.zeros((p_, K)), np.zeros((p_, K)), np.zeros((n_, K)), np.zeros(K)
    K_eff, norm0 = K, None
    for h in range(K):
        w = Xh.T @ yh
        norm0 = np.linalg.norm(w) if norm0 is None else norm0
        if np.linalg.norm(w) < 1e-8 * norm0:
            K_eff = h
            break
        w = w / np.linalg.norm(w)
        z = Xh @ w
        ph = Xh.T @ z / (z @ z)
        dh = (yh @ z) / (z @ z)
        Xh = Xh - np.outer(z, ph)
        yh = yh - dh * z
        W[:, h], P[:, h], Z[:, h], dd[h] = w, ph, z, dh
    B = np.zeros((p_, K))
    # incremental inverse is overkill; K is small in most of our uses
    for m in range(1, K_eff + 1):
        W_star = W[:, :m] @ inv(P[:, :m].T @ W[:, :m])
        B[:, m - 1] = W_star @ dd[:m]
    B[:, K_eff:] = B[:, [K_eff - 1]]
    if return_details:
        return B, {"W": W, "P": P, "Z": Z, "d": dd}
    return B


ols_path = lambda Xs, yc, K: np.linalg.lstsq(Xs, yc, rcond=None)[0][:, None]


def cv_mse_all_k(path_fn, Xtr, ytr, gtr, K, n_folds=N_FOLDS, return_fold=False):
    folds = list(GroupKFold(n_splits=n_folds).split(Xtr, ytr, gtr))
    sse = np.zeros(K)
    fold_mse = []
    for tr, va in folds:
        pr = predictions_all_k(path_fn, Xtr[tr], ytr[tr], Xtr[va], K)
        e = (ytr[va][:, None] - pr) ** 2
        sse += e.sum(0)
        fold_mse.append(e.mean(0))
    if return_fold:
        return sse / len(ytr), np.array(fold_mse)
    return sse / len(ytr)


def split(seed=SEED, test_size=0.2):
    return next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(X_raw, y_raw, groups))

import warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import lasso_path

LAMBDAS = np.logspace(-1, 4, 60)            # ridge penalties (on sum of squares scale, standardized X)
ALPHAS = np.logspace(-5, -1.5, 50)[::-1]    # lasso penalties (sklearn scale)


def ridge_path(Xs, yc, _K):
    U, d, Vt = svd(Xs, full_matrices=False)
    uy = U.T @ yc
    return Vt.T @ ((d / (d**2 + LAMBDAS[:, None])) * uy).T   # p x len(LAMBDAS)


def lasso_p(Xs, yc, _K):
    _, coefs, _ = lasso_path(Xs, yc, alphas=ALPHAS, max_iter=5000, tol=1e-4)
    return coefs                                              # p x len(ALPHAS)


def choose(cv, fold):
    i_min = int(np.argmin(cv))
    se = fold[:, i_min].std(ddof=1) / np.sqrt(fold.shape[0])
    i_1se = int(np.argmax(cv <= cv[i_min] + se))              # smallest k within 1 SE of the minimum
    return i_min, i_1se


def one(seed):
    tr, te = split(seed)
    Xtr, ytr, gtr, Xte, yte = X_raw[tr], y_raw[tr], groups[tr], X_raw[te], y_raw[te]
    out = {"seed": seed, "test_states": sorted(np.unique(groups[te]).tolist()), "n_test": len(te),
           "var_test": yte.var()}
    out["mean"] = ((yte - ytr.mean())**2).mean()
    pr = predictions_all_k(ols_path, Xtr, ytr, Xte, 1)[:, 0]
    out["OLS"] = ((yte - pr)**2).mean()
    for nm, fn, K in (("PCR", pcr_path, p), ("PLS", pls_path, p), ("Ridge", ridge_path, len(LAMBDAS)), ("Lasso", lasso_p, len(ALPHAS))):
        cv, fold = cv_mse_all_k(fn, Xtr, ytr, gtr, K, return_fold=True)
        i_min, i_1se = choose(cv, fold)
        pt = predictions_all_k(fn, Xtr, ytr, Xte, K)
        mt = ((yte[:, None] - pt)**2).mean(0)
        out[nm] = mt[i_min]; out[nm + "_k"] = i_min + 1
        if nm in ("PCR", "PLS"):
            out[nm + "_1se"] = mt[i_1se]; out[nm + "_k1se"] = i_1se + 1
        if nm == "Lasso":
            Xs_tr, _ = prep(Xtr, Xte)
            out["Lasso_nvar"] = int((np.abs(lasso_p(Xs_tr, ytr - ytr.mean(), 0)[:, i_min]) > 1e-10).sum())
        if nm == "PLS":   # per-state residuals of PLS for this split
            r = yte - pt[:, i_min]
            out["state_resid"] = pd.Series(r).groupby(groups[te]).agg(["mean", lambda v: (v**2).mean(), "size"]).values.tolist()
            out["state_ids"] = sorted(np.unique(groups[te]).tolist())
    return out



def pc_vs_y():
    tr, te = split()
    Xs, _ = prep(X_raw[tr], X_raw[te]); yc = y_raw[tr] - y_raw[tr].mean()
    U, d, Vt = svd(Xs, full_matrices=False)
    print("Training sample: share of the variance of X and R2 with y of each principal component")
    for k in range(10):
        z = Xs @ Vt[k]
        print(f"  PC{k+1:<2d} var(X) {d[k]**2/(d**2).sum():.3f}   R2 with y {np.corrcoef(z, yc)[0, 1]**2:.3f}")
    for k in (6, 7):
        z = Xs @ Vt[k]
        c = np.array([np.corrcoef(Xs[:, j], z)[0, 1] for j in range(p)])
        print(f"  predictors most correlated with PC{k+1}:", [FEATURES[i] for i in np.argsort(-np.abs(c))[:5]])


def best_single_predictor():
    Xf = np.where(np.isnan(X_raw), np.nanmedian(X_raw, 0), X_raw)
    Xs = (Xf - Xf.mean(0)) / Xf.std(0); yc = y_raw - y_raw.mean()
    c = np.array([np.corrcoef(Xs[:, j], yc)[0, 1] for j in range(p)])
    j = np.argmax(np.abs(c))
    z1 = pls_path(Xs, yc, 1, return_details=True)[1]["Z"][:, 0]
    print(f"Best single predictor: {FEATURES[j]} (corr {c[j]:+.3f}); first PLS component: corr {abs(np.corrcoef(z1, yc)[0, 1]):.3f}")


def sign_reversals():
    """Table 3: sign reversals on the whole sample (penalty / k chosen by CV on the training states)."""
    tr, te = split()
    Xf = np.where(np.isnan(X_raw), np.nanmedian(X_raw, 0), X_raw)
    Xs = (Xf - Xf.mean(0)) / Xf.std(0); yc = y_raw - y_raw.mean()
    c = np.array([np.corrcoef(Xs[:, j], yc)[0, 1] for j in range(p)]); strong = np.abs(c) > 0.3
    print("\nTable 3, sign reversals (|corr| > 0.3, whole sample):")
    for nm, fn, K in (("Ridge", ridge_path, len(LAMBDAS)), ("Lasso", lasso_p, len(ALPHAS))):
        i = int(np.argmin(cv_mse_all_k(fn, X_raw[tr], y_raw[tr], groups[tr], K)))
        b = fn(Xs, yc, K)[:, i]
        print(f"  {nm}: {int(((np.sign(b) == -np.sign(c)) & strong).sum())} reversals, "
              f"{int(((np.abs(b) <= 1e-10) & strong).sum())} strongly correlated predictors set to 0")


if __name__ == "__main__":
    best_single_predictor()
    pc_vs_y()
    o = one(SEED)   # the report's split
    print("\nReport split, test R2:")
    for m in ("OLS", "PCR", "PLS", "Ridge", "Lasso"):
        print(f"  {m:5s} {1 - o[m] / o['var_test']:.3f}" + (f"  (k = {o[m + '_k']})" if m in ("PCR", "PLS") else ""))
    print(f"  Lasso keeps {o['Lasso_nvar']} of the {p} predictors")
    sign_reversals()
