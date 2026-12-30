"""DPN-MRONJ M1 + M2-V1 + M3: conditional Gaussian differential networks and severity classification.

Requires the standalone direction-2 data.py (M0) in the same directory.
Run: python model.py --confirm-one-row-per-patient
Optional: --file PATH --sheet NAME
Only output: m3_summary.json. Fixed V1 parameters; numerical verification only, no performance evaluation or tuning.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.special import expit, logsumexp
from scipy.stats import multivariate_normal
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from data import SEED, FoldPreprocessor, load_cohort, stratified_splits


def sym(a):
    return (a + a.T) * 0.5


def floor_cov(a, floor):
    """Exact covariance M-step under Sigma >= floor * I."""
    e, v = np.linalg.eigh(sym(a))
    return sym((v * np.maximum(e, floor)) @ v.T)


def patterns(x):
    mask = np.isfinite(x)
    unique, inverse = np.unique(mask, axis=0, return_inverse=True)
    return [(np.flatnonzero(inverse == j), np.flatnonzero(m), np.flatnonzero(~m))
            for j, m in enumerate(unique)]


def observed_loglik(x, mean, cov, groups):
    """Log p(X_observed | C, y); all-missing rows contribute zero."""
    ll = 0.0
    for ix, o, _ in groups:
        if not len(o):
            continue
        v = cov[np.ix_(o, o)]
        chol = cho_factor(v, lower=True, check_finite=False)
        d = x[np.ix_(ix, o)] - mean[np.ix_(ix, o)]
        q = np.sum(d.T * cho_solve(chol, d.T, check_finite=False))
        logdet = 2 * np.log(np.diag(chol[0])).sum()
        ll -= 0.5 * (len(ix) * (len(o) * np.log(2 * np.pi) + logdet) + q)
    return float(ll)


def expected_moments(x, mean, cov, groups, y):
    """Conditional E[X] and class sums of Cov[X | X_obs,C,y].

    Observed coordinates stay unchanged. Conditional covariance is nonzero
    only in the missing-by-missing block. Do not treat E[X] as actual data.
    """
    ex = x.copy()
    p = x.shape[1]
    uncertainty = np.zeros((2, p, p))
    for ix, o, m in groups:
        if not len(m):
            continue
        if len(o):
            oo = cov[np.ix_(o, o)]
            om = cov[np.ix_(o, m)]
            gain = cho_solve(cho_factor(oo, lower=True, check_finite=False),
                             om, check_finite=False)
            delta = x[np.ix_(ix, o)] - mean[np.ix_(ix, o)]
            ex[np.ix_(ix, m)] = mean[np.ix_(ix, m)] + delta @ gain
            var = sym(cov[np.ix_(m, m)] - om.T @ gain)
        else:
            ex[np.ix_(ix, m)] = mean[np.ix_(ix, m)]
            var = cov[np.ix_(m, m)]
        for k in (0, 1):
            uncertainty[k][np.ix_(m, m)] += np.count_nonzero(y[ix] == k) * var
    return ex, uncertainty


class ContextGaussianM1:
    """Model x | c,y=k ~ N(mu[k]+c @ B, Sigma_shared).

    B has shape (context_dimension, p); transpose gives the convention in
    the proposal. Optimize observed log-likelihood - ridge/2 * ||B||_F^2,
    with Sigma >= cov_floor*I. Class means are not penalized. The ECM
    algorithm uses exact E-step, conditional regression and covariance steps.
    """
    def __init__(self, ridge=1.0, cov_floor=1e-4, max_iter=200, tol=1e-7):
        if ridge <= 0 or cov_floor <= 0 or max_iter < 1 or tol <= 0:
            raise ValueError('ridge, cov_floor, max_iter and tol must be positive')
        self.ridge = float(ridge)
        self.cov_floor = float(cov_floor)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.fitted = False

    @staticmethod
    def _validate(x, c, y):
        x, c, y = np.asarray(x, float), np.asarray(c, float), np.asarray(y)
        if x.ndim != 2 or c.ndim != 2 or y.ndim != 1 or len(x) != len(c) or len(x) != len(y):
            raise ValueError('X, C and y must be aligned matrices/vectors')
        if x.shape[1] == 0 or np.isinf(x).any() or not np.isfinite(c).all():
            raise ValueError('Invalid X or C; missing X must be NaN, C must be finite')
        if set(np.unique(y)) != {0, 1}:
            raise ValueError('Both classes required')
        y = y.astype(int)
        if any((np.isfinite(x[y == k]).sum(axis=0) < 2).any() for k in (0, 1)):
            raise ValueError('At least two observed values per lab and class required')
        return x, c, y

    def _score(self, x, d, a, cov, groups):
        ll = observed_loglik(x, d @ a, cov, groups)
        obj = ll - 0.5 * self.ridge * np.sum(a[2:] ** 2)
        return ll, float(obj)

    def fit(self, X, C, y):
        self.fitted = False
        x, c, y = self._validate(X, C, y)
        n, p = x.shape
        d = np.column_stack([(y == 0).astype(float), (y == 1).astype(float), c])
        penalty = np.diag(np.r_[0., 0., np.ones(c.shape[1])])
        groups = patterns(x)
        # Initialization only: fit each outcome using its observed rows.
        a = np.empty((d.shape[1], p))
        for j in range(p):
            keep = np.isfinite(x[:, j])
            dj = d[keep]
            a[:, j] = np.linalg.solve(dj.T @ dj + self.ridge * penalty,
                                      dj.T @ x[keep, j])
        resid = x - d @ a
        cov = floor_cov(np.diag(np.nanmean(resid ** 2, axis=0)), self.cov_floor)
        gram = d.T @ d
        ll, obj = self._score(x, d, a, cov, groups)
        self.loglik_history = [ll]
        self.objective_history = [obj]
        self.converged = False
        self.stop_reason = 'max_iter'
        for _ in range(self.max_iter):
            ex, uncertainty = expected_moments(x, d @ a, cov, groups, y)
            # Conditional M-step for A: D'D A + ridge P A Sigma = D'E[X].
            # Rotate by Sigma eigenvectors to solve p small SPD systems.
            eig, u = np.linalg.eigh(cov)
            rhs = (d.T @ ex) @ u
            rotated = np.column_stack([
                np.linalg.solve(gram + self.ridge * eig[j] * penalty, rhs[:, j])
                for j in range(p)])
            new_a = rotated @ u.T
            res = ex - d @ new_a
            new_cov = floor_cov((res.T @ res + uncertainty.sum(axis=0)) / n,
                                self.cov_floor)
            new_ll, new_obj = self._score(x, d, new_a, new_cov, groups)
            if not np.isfinite(new_obj):
                raise FloatingPointError('Non-finite ECM objective')
            change = new_obj - obj
            numerical_slack = 1e-9 * (1 + abs(obj))
            if change < -numerical_slack:
                raise FloatingPointError(f'Penalized objective decreased: {change:.6g}')
            a, cov = new_a, new_cov
            self.loglik_history.append(new_ll)
            self.objective_history.append(new_obj)
            if abs(change) <= self.tol * (1 + abs(obj)):
                self.converged = True
                self.stop_reason = 'relative_objective_tolerance'
                break
            obj = new_obj
        self.mu = a[:2].copy()
        self.B = a[2:].copy()
        self.cov = cov.copy()
        self.n_iter = len(self.objective_history) - 1
        self.fitted = True
        return self

    def adjust(self, X, C):
        """Label-free adjustment r = X - C B. NaNs stay missing."""
        if not self.fitted:
            raise RuntimeError('Fit M1 first')
        x, c = np.asarray(X, float), np.asarray(C, float)
        if x.ndim != 2 or c.ndim != 2 or x.shape != (len(c), self.B.shape[1]) or c.shape[1] != self.B.shape[0]:
            raise ValueError('Feature dimensions do not match training')
        if np.isinf(x).any() or not np.isfinite(c).all():
            raise ValueError('Invalid input')
        return x - c @ self.B

    def training_moments(self, X, C, y, covariances=None):
        """Expected within-class residual scatter for future M2.

        Uses known TRAINING labels only. If class-specific covariances are
        supplied later, recompute conditional moments separately by class.
        The returned covariance matrices include missing conditional variance.
        """
        x, c, y = self._validate(X, C, y)
        r = self.adjust(x, c)
        out = []
        for k in (0, 1):
            rk = r[y == k]
            cov = self.cov if covariances is None else np.asarray(covariances[k], float)
            means = np.broadcast_to(self.mu[k], rk.shape)
            e, v = expected_moments(rk, means, cov, patterns(rk), np.full(len(rk), k))
            res = e - means
            scatter = sym(res.T @ res + v[k])
            out.append({'n': len(rk), 'mean': e.mean(axis=0),
                        'scatter': scatter, 'cov': scatter / len(rk),
                        'missing_uncertainty_trace': float(np.trace(v[k]))})
        return out


def corr_diagnostic(x, r, y):
    """Descriptive within-class, observed-pair correlations; not inference."""
    result = {}
    for k in (0, 1):
        before, after = [], []
        xx, rr = x[y == k], r[y == k]
        for j in range(xx.shape[1]):
            for l in range(j + 1, xx.shape[1]):
                keep = np.isfinite(xx[:, j]) & np.isfinite(xx[:, l])
                a, b = xx[keep][:, [j, l]], rr[keep][:, [j, l]]
                if len(a) >= 3 and (a.std(axis=0) > 1e-12).all() and (b.std(axis=0) > 1e-12).all():
                    before.append(np.corrcoef(a.T)[0, 1])
                    after.append(np.corrcoef(b.T)[0, 1])
        a, b = np.asarray(before), np.asarray(after)
        result[str(k)] = {'n_pairs': len(a),
                          'mean_abs_correlation_before': float(np.abs(a).mean()) if len(a) else None,
                          'mean_abs_correlation_after': float(np.abs(b).mean()) if len(b) else None,
                          'mean_abs_correlation_change': float(np.abs(b-a).mean()) if len(a) else None}
    return result


def cov_stats(cov):
    e = np.linalg.eigvalsh(cov)
    return {'min_eigenvalue': float(e[0]), 'max_eigenvalue': float(e[-1]),
            'condition_number': float(e[-1]/e[0]) if e[0] > 0 else None}


def smoke_fold(train, test, *, ridge, cov_floor, max_iter, tol):
    t0 = time.perf_counter()
    m = ContextGaussianM1(ridge, cov_floor, max_iter, tol).fit(train.X, train.C, train.y)
    r = m.adjust(train.X, train.C)
    rt = m.adjust(test.X, test.C)  # intentionally never uses test.y
    if not np.array_equal(np.isnan(rt), ~test.mask) or not np.isfinite(rt[test.mask]).all():
        raise RuntimeError('Test transform failed mask/finite-value check')
    if not np.array_equal(np.isnan(r), ~train.mask):
        raise RuntimeError('Training mask changed')
    moments = m.training_moments(train.X, train.C, train.y)
    stats = cov_stats(m.cov)
    if stats['min_eigenvalue'] <= 0:
        raise RuntimeError('Shared covariance is not positive definite')
    return {
        'train_n': len(train.X), 'test_n': len(test.X),
        'train_class_counts': np.bincount(train.y, minlength=2).tolist(),
        'feature_names': list(train.feature_names), 'feature_groups': list(train.feature_groups),
        'context_names': list(train.context_names),
        'converged': m.converged, 'stop_reason': m.stop_reason, 'iterations': m.n_iter,
        'observed_loglik_history': m.loglik_history,
        'penalized_objective_history': m.objective_history,
        'min_objective_increment': float(np.min(np.diff(m.objective_history))),
        'shared_covariance': stats,
        'B_context_by_lab': m.B.tolist(), 'class_means': m.mu.tolist(),
        'shared_covariance_matrix': m.cov.tolist(),
        'within_class_observed_pair_diagnostics': corr_diagnostic(train.X, r, train.y),
        'class_expected_scatter_diagnostics': [
            {'class': k, 'n': z['n'], 'missing_uncertainty_trace': z['missing_uncertainty_trace'],
             **cov_stats(z['cov'])} for k, z in enumerate(moments)],
        'test_interface': {'shape': list(rt.shape), 'missing_mask_preserved': True,
                           'observed_values_finite': True, 'uses_test_labels': False},
        'elapsed_seconds': round(time.perf_counter()-t0, 3)
    }



def soft_threshold_offdiag(a, threshold):
    z = np.sign(a) * np.maximum(np.abs(a) - threshold, 0.)
    np.fill_diagonal(z, np.diag(a))
    return sym(z)


def system_blocks(feature_groups):
    """Partition unique off-diagonal edges into disjoint unordered system pairs.

    Each block is (system_a, system_b, row_indices, col_indices, sqrt(m)).
    A within-system block excludes its diagonal and counts each edge once.
    """
    labels = list(feature_groups)
    if not labels or any(not isinstance(g, str) or not g for g in labels):
        raise ValueError('Each retained lab requires a nonempty system label')
    names = list(dict.fromkeys(labels))
    order = {g: i for i, g in enumerate(names)}
    pairs = {(a, b): [] for i, a in enumerate(names) for b in names[i:]}
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            key = tuple(sorted((labels[i], labels[j]), key=order.get))
            pairs[key].append((i, j))
    blocks = []
    for (a, b), edges in pairs.items():
        if edges:
            i, j = np.asarray(edges, dtype=int).T
            blocks.append((a, b, i, j, float(np.sqrt(len(i)))))
    return blocks


def group_norm(delta, blocks):
    # Factor 2 makes the unique-edge convention consistent with full
    # symmetric off-diagonal L1 penalties (each edge counted twice).
    return float(2 * sum(w * np.linalg.norm(delta[i, j])
                         for _, _, i, j, w in blocks))


def differential_prox(a, lam_edge, lam_group, rho, blocks):
    """Exact prox: entrywise soft-threshold, then disjoint block shrinkage.

    In unique-edge coordinates the quadratic is rho/2 * ||d-v||^2,
    and penalties are 2*lam_edge*L1 + 2*lam_group*sum sqrt(m)*L2.
    The diagonal is never penalized.
    """
    z = soft_threshold_offdiag(a, 2 * lam_edge / rho)
    if lam_group:
        for _, _, i, j, w in blocks:
            v = z[i, j]
            norm = np.linalg.norm(v)
            cutoff = 2 * lam_group * w / rho
            v = v * max(0., 1 - cutoff / norm) if norm > 0 else v
            z[i, j] = z[j, i] = v
    return z


def precision_penalty(theta, lam_shared, lam_edge, lam_group=0., blocks=()):
    shared = (theta[0] + theta[1]) / 2
    delta = theta[1] - theta[0]
    off = ~np.eye(shared.shape[0], dtype=bool)
    return float(lam_shared * np.abs(shared[off]).sum() +
                 lam_edge * np.abs(delta[off]).sum() +
                 lam_group * group_norm(delta, blocks))


def precision_loss(theta, scatter, weights, lam_shared, lam_edge,
                   lam_group=0., blocks=()):
    value = precision_penalty(theta, lam_shared, lam_edge, lam_group, blocks)
    for k in (0, 1):
        chol = np.linalg.cholesky(theta[k])
        value += weights[k] * (np.sum(scatter[k] * theta[k]) -
                               2 * np.log(np.diag(chol)).sum())
    return float(value)


def joint_precision_admm(scatter, weights, initial, *, lam_shared, lam_edge,
                         cov_floor, rho=0.5, max_iter=4000, abs_tol=1e-6,
                         rel_tol=1e-5, lam_group=0., blocks=()):
    """Convex conditional M-step: weighted Gaussian loss + shared/difference L1.

    Split T_k=Z_k. T update is spectral; Z update soft-thresholds the
    midpoint and difference independently. Diagonals are unpenalized.
    Covariance lower bound corresponds to a precision upper bound.
    Return the consensus Z (exact sparsity), only if SPD and feasible.
    """
    p = scatter.shape[1]
    z = np.array(initial, dtype=float, copy=True)
    t = z.copy()
    u = np.zeros_like(z)
    converged = False
    for it in range(1, max_iter + 1):
        for k in (0, 1):
            w = weights[k]
            h, v = np.linalg.eigh(sym(rho * (z[k] - u[k]) - w * scatter[k]))
            root = np.hypot(h, 2 * np.sqrt(rho * w))
            # Stable positive quadratic root, including negative h.
            eig = np.empty_like(h)
            pos = h >= 0
            eig[pos] = (h[pos] + root[pos]) / (2 * rho)
            eig[~pos] = 2 * w / (root[~pos] - h[~pos])
            t[k] = sym((v * np.minimum(eig, 1 / cov_floor)) @ v.T)
        old_z = z.copy()
        v = t + u
        shared = soft_threshold_offdiag((v[0] + v[1]) / 2,
                                         lam_shared / (2 * rho))
        delta = differential_prox(v[1] - v[0], lam_edge, lam_group, rho, blocks)
        z = np.stack([shared - delta / 2, shared + delta / 2])
        u += t - z
        primal = float(np.linalg.norm(t - z))
        dual = float(rho * np.linalg.norm(z - old_z))
        ep = np.sqrt(2 * p * p) * abs_tol + rel_tol * max(np.linalg.norm(t), np.linalg.norm(z))
        ed = np.sqrt(2 * p * p) * abs_tol + rel_tol * rho * np.linalg.norm(u)
        if primal <= ep and dual <= ed:
            e = np.linalg.eigvalsh(z)
            if e.min() > 0 and e.max() <= 1 / cov_floor:
                converged = True
                break
        if it % 10 == 0:
            new_rho = rho
            if primal > 10 * dual:
                new_rho = min(2 * rho, 100.)
            elif dual > 10 * primal:
                new_rho = max(rho / 2, 1e-4)
            if new_rho != rho:
                u *= rho / new_rho
                rho = new_rho
    info = {'converged': converged, 'iterations': it, 'primal_residual': primal,
            'dual_residual': dual, 'primal_tolerance': float(ep),
            'dual_tolerance': float(ed), 'final_rho': rho}
    if not converged:
        raise RuntimeError(f'ADMM did not converge to feasible consensus: {info}')
    return z, info


def class_covariances(theta):
    p = theta.shape[1]
    return np.stack([sym(cho_solve(cho_factor(t, lower=True), np.eye(p))) for t in theta])


def partial_correlations(theta):
    d = np.sqrt(np.diagonal(theta, axis1=-2, axis2=-1))
    r = -theta / (d[:, :, None] * d[:, None, :])
    for a in r:
        np.fill_diagonal(a, 1.)
    return r


class DifferentialGaussianM2:
    """M2-V1/V2: EM/ECM with a joint ADMM precision M-step.

    Minimize -2/n * observed log likelihood + ridge/n * ||B||^2
    + lam_shared * ||(Theta0+Theta1)/2||_{1,off}
    + lam_edge * ||Theta1-Theta0||_{1,off}
    + 2 * lam_group * sum sqrt(m_ab) ||delta_ab(unique edges)||_2.
    M1 is the initializer, not a fixed imputer. Both conditional means and
    B are re-estimated with class-specific precision. lam_group=0 recovers V1.
    """
    def __init__(self, ridge=1., cov_floor=1e-4, lam_shared=.04, lam_edge=.02,
                 max_iter=100, tol=1e-6, admm_max_iter=4000,
                 admm_abs_tol=1e-6, admm_rel_tol=1e-5, admm_rho=.5, lam_group=0.):
        if min(ridge, cov_floor, lam_shared, lam_edge, tol, admm_abs_tol,
               admm_rel_tol, admm_rho) <= 0 or min(max_iter, admm_max_iter) < 1:
            raise ValueError('M2 settings must be positive')
        if not np.isfinite(lam_group) or lam_group < 0:
            raise ValueError('lam_group must be finite and nonnegative')
        self.lam_group = float(lam_group)
        self.ridge, self.cov_floor = ridge, cov_floor
        self.lam_shared, self.lam_edge = lam_shared, lam_edge
        self.max_iter, self.tol = max_iter, tol
        self.admm_options = dict(cov_floor=cov_floor, lam_shared=lam_shared,
                                 lam_edge=lam_edge, rho=admm_rho,
                                 max_iter=admm_max_iter, abs_tol=admm_abs_tol,
                                 rel_tol=admm_rel_tol)
        self.fitted = False

    def fit(self, X, C, y, initializer=None, feature_groups=None):
        self.fitted = False
        x, c, y = ContextGaussianM1._validate(X, C, y)
        n, p = x.shape
        if feature_groups is None:
            if self.lam_group > 0:
                raise ValueError('V2 requires feature_groups aligned with X')
            self.blocks = []
        else:
            if len(feature_groups) != p:
                raise ValueError('feature_groups length must equal X columns')
            self.blocks = system_blocks(feature_groups)
        if initializer is None:
            initializer = ContextGaussianM1(self.ridge, self.cov_floor).fit(x, c, y)
        if not initializer.fitted or not initializer.converged:
            raise RuntimeError('M1 must converge before M2')
        a = np.vstack([initializer.mu, initializer.B])
        d = np.column_stack([y == 0, y == 1, c]).astype(float)
        q = d.shape[1]
        xs, ds = [x[y == k] for k in (0, 1)], [d[y == k] for k in (0, 1)]
        ns = np.bincount(y, minlength=2)
        weights = ns / n
        groups = [patterns(v) for v in xs]
        theta = np.repeat(cho_solve(cho_factor(initializer.cov, lower=True), np.eye(p))[None], 2, axis=0)
        theta = np.stack([sym(t) for t in theta])
        cov = class_covariances(theta)
        gram = [v.T @ v for v in ds]
        penalty = np.diag(np.r_[0., 0., np.ones(q - 2)])
        ridge_matrix = self.ridge * np.kron(np.eye(p), penalty)

        def score(a, theta, cov):
            ll = sum(observed_loglik(xs[k], ds[k] @ a, cov[k], groups[k]) for k in (0, 1))
            loss = (-2 * ll + self.ridge * np.sum(a[2:] ** 2)) / n
            loss += precision_penalty(theta, self.lam_shared, self.lam_edge, self.lam_group, self.blocks)
            return float(ll), float(loss)

        ll, loss = score(a, theta, cov)
        self.loglik_history, self.loss_history = [ll], [loss]
        self.admm_history = []
        self.converged = False
        self.stop_reason = 'max_iter'
        for _ in range(self.max_iter):
            ex, uncertainty = [], []
            for k in (0, 1):
                e, v = expected_moments(xs[k], ds[k] @ a, cov[k], groups[k],
                                        np.full(ns[k], k, dtype=int))
                ex.append(e)
                uncertainty.append(v[k])
            # Exact conditional mean update with class-specific precisions:
            # sum_k Dk'Dk A Theta_k + ridge P A = sum_k Dk'Ex_k Theta_k.
            lhs = ridge_matrix.copy()
            rhs = np.zeros((q, p))
            for k in (0, 1):
                lhs += np.kron(theta[k], gram[k])
                rhs += ds[k].T @ ex[k] @ theta[k]
            new_a = solve(sym(lhs), rhs.ravel(order='F'), assume_a='pos').reshape((q, p), order='F')
            scat = []
            for k in (0, 1):
                res = ex[k] - ds[k] @ new_a
                scat.append(sym((res.T @ res + uncertainty[k]) / ns[k]))
            scat = np.stack(scat)
            new_theta, ad = joint_precision_admm(scat, weights, theta, lam_group=self.lam_group, blocks=self.blocks, **self.admm_options)
            old_q = precision_loss(theta, scat, weights, self.lam_shared, self.lam_edge, self.lam_group, self.blocks)
            new_q = precision_loss(new_theta, scat, weights, self.lam_shared, self.lam_edge, self.lam_group, self.blocks)
            ad['precision_subproblem_improvement'] = old_q - new_q
            # Approximate ADMM solutions must not silently break generalized EM.
            slack = 1e-8 * (1 + abs(old_q))
            if new_q > old_q + slack:
                raise FloatingPointError(f'Precision conditional objective increased: {new_q-old_q:.6g}')
            new_cov = class_covariances(new_theta)
            new_ll, new_loss = score(new_a, new_theta, new_cov)
            if not np.isfinite(new_loss):
                raise FloatingPointError('Nonfinite M2 loss')
            change = loss - new_loss
            if change < -1e-8 * (1 + abs(loss)):
                raise FloatingPointError(f'M2 observed penalized loss increased: {-change:.6g}')
            a, theta, cov = new_a, new_theta, new_cov
            self.loglik_history.append(new_ll)
            self.loss_history.append(new_loss)
            self.admm_history.append(ad)
            if abs(change) <= self.tol * (1 + abs(loss)):
                self.converged = True
                self.stop_reason = 'relative_loss_tolerance'
                break
            loss = new_loss
        self.mu, self.B, self.theta, self.cov = a[:2], a[2:], theta, cov
        self.shared = (theta[0] + theta[1]) / 2
        self.delta = theta[1] - theta[0]
        self.partial = partial_correlations(theta)
        self.n_iter = len(self.admm_history)
        self.fitted = True
        return self

    def adjust(self, X, C):
        if not self.fitted:
            raise RuntimeError('Fit M2 first')
        x, c = np.asarray(X, float), np.asarray(C, float)
        if x.ndim != 2 or c.ndim != 2 or x.shape != (len(c), self.B.shape[1]) or c.shape[1] != self.B.shape[0]:
            raise ValueError('M2 input shape mismatch')
        if np.isinf(x).any() or not np.isfinite(c).all():
            raise ValueError('Invalid input')
        return x - c @ self.B


def m2_smoke_fold(train, test, *, m1_config, m2_config, initializer=None):
    start = time.perf_counter()
    m1 = initializer if initializer is not None else ContextGaussianM1(**m1_config).fit(train.X, train.C, train.y)
    initial = m1.training_moments(train.X, train.C, train.y)
    m = DifferentialGaussianM2(**m2_config).fit(train.X, train.C, train.y, initializer=m1, feature_groups=train.feature_groups)
    rt = m.adjust(test.X, test.C)  # No test labels; no prediction/likelihood scoring.
    if not np.array_equal(np.isnan(rt), ~test.mask) or not np.isfinite(rt[test.mask]).all():
        raise RuntimeError('M2 test interface failed')
    p = len(train.feature_names)
    upper = np.triu_indices(p, 1)
    delta_rho = m.partial[1] - m.partial[0]
    nz = np.abs(m.delta[upper]) > 1e-8
    nz_shared = np.abs(m.shared[upper]) > 1e-8
    edges = []
    for j, l in zip(*upper):
        if abs(m.delta[j, l]) > 1e-8:
            edges.append({'a': train.feature_names[j], 'b': train.feature_names[l],
                          'delta_precision': float(m.delta[j, l]),
                          'delta_partial_correlation': float(delta_rho[j, l])})
    edges.sort(key=lambda v: abs(v['delta_precision']), reverse=True)
    return {'train_n': len(train.X), 'test_n': len(test.X),
            'train_class_counts': np.bincount(train.y, minlength=2).tolist(),
            'feature_names': list(train.feature_names), 'feature_groups': list(train.feature_groups),
            'context_names': list(train.context_names), 'm1_converged': m1.converged,
            'converged': m.converged, 'stop_reason': m.stop_reason, 'iterations': m.n_iter,
            'observed_loglik_history': m.loglik_history, 'penalized_loss_history': m.loss_history,
            'min_loss_decrease': float(np.min(-np.diff(m.loss_history))),
            'admm_history': m.admm_history,
            'm1_class_covariance_diagnostics': [cov_stats(v['cov']) for v in initial],
            'm2_class_covariance_diagnostics': [cov_stats(v) for v in m.cov],
            'precision_diagnostics': [cov_stats(v) for v in m.theta],
            'shared_precision_diagnostics': cov_stats(m.shared),
            'n_possible_edges': len(nz), 'n_shared_edges': int(nz_shared.sum()),
            'n_differential_precision_edges': int(nz.sum()),
            'shared_sparsity': float(1-nz_shared.mean()), 'difference_sparsity': float(1-nz.mean()),
            'lambda_group': m.lam_group,
            'system_group_norm': group_norm(m.delta, m.blocks),
            'system_blocks': [dict(system_a=a, system_b=b, n_possible_edges=len(i), weight=w,
                                   n_nonzero_edges=int((np.abs(m.delta[i, j]) > 1e-8).sum()),
                                   delta_precision_l2=float(np.linalg.norm(m.delta[i, j])),
                                   delta_partial_rms=float(np.sqrt(np.mean(delta_rho[i, j] ** 2))))
                              for a, b, i, j, w in m.blocks],
            'n_active_system_blocks': sum(bool((np.abs(m.delta[i, j]) > 1e-8).any()) for _, _, i, j, _ in m.blocks),
            'delta_precision_diagonal': np.diag(m.delta).tolist(),
            'n_differential_partial_edges_abs_gt_0_05': int((np.abs(delta_rho[upper]) > .05).sum()),
            'delta_precision_frobenius': float(np.linalg.norm(m.delta)),
            'delta_partial_correlation_frobenius': float(np.linalg.norm(delta_rho)),
            'B_context_by_lab': m.B.tolist(), 'class_means': m.mu.tolist(),
            'shared_precision': m.shared.tolist(), 'difference_precision': m.delta.tolist(),
            'class_partial_correlations': m.partial.tolist(),
            'selected_differential_precision_edges': edges,
            'test_interface': {'shape': list(rt.shape), 'missing_mask_preserved': True,
                               'observed_values_finite': True, 'uses_test_labels': False},
            'elapsed_seconds': round(time.perf_counter() - start, 3)}


def fold_stability(folds):
    # Descriptive only: overlapping training folds are not independent replicates.
    by_fold = [{(v['a'], v['b']): np.sign(v['delta_precision'])
                for v in f['selected_differential_precision_edges']} for f in folds]
    jaccard = []
    empty_pairs = 0
    for i in range(len(by_fold)):
        for j in range(i):
            a, b = set(by_fold[i]), set(by_fold[j])
            if a | b:
                jaccard.append(len(a & b) / len(a | b))
            else:
                empty_pairs += 1
    all_edges = set().union(*(set(v) for v in by_fold))
    stable = []
    for a, b in sorted(all_edges):
        signs = [v.get((a, b), 0) for v in by_fold]
        pos, neg = signs.count(1), signs.count(-1)
        stable.append({'a': a, 'b': b, 'selected_folds': pos+neg,
                       'positive_folds': pos, 'negative_folds': neg})
    stable.sort(key=lambda v: (v['selected_folds'], max(v['positive_folds'], v['negative_folds'])), reverse=True)
    return {'mean_pairwise_support_jaccard': float(np.mean(jaccard)) if jaccard else None,
            'n_both_empty_fold_pairs': empty_pairs,
            'n_edges_selected_in_all_folds_same_sign': sum(max(v['positive_folds'], v['negative_folds']) == len(folds) for v in stable) if folds else 0,
            'edge_selection_counts': stable, 'warning': 'Overlapping folds; not formal reproducibility or statistical significance.'}


def summarize_version(folds):
    stability = fold_stability(folds)
    if not folds:
        return stability
    # Compute partial-correlation stability separately from precision support.
    names = folds[0]['feature_names']
    if any(f['feature_names'] != names for f in folds):
        stability['partial_stability_note'] = 'Skipped: retained lab sets differ between folds.'
        return stability
    d = np.stack([np.asarray(f['class_partial_correlations'])[1] -
                  np.asarray(f['class_partial_correlations'])[0] for f in folds])
    i, j = np.triu_indices(len(names), 1)
    v = d[:, i, j]
    same = (v > .05).all(axis=0) | (v < -.05).all(axis=0)
    precision_same = {(e['a'], e['b']) for e in stability['edge_selection_counts']
                      if max(e['positive_folds'], e['negative_folds']) == len(folds)}
    stability['stable_partial_edges'] = [dict(a=names[a], b=names[b],
        mean_delta_partial=float(v[:, t].mean()), min_abs_delta_partial=float(np.abs(v[:, t]).min()),
        precision_support_same_sign=(names[a], names[b]) in precision_same)
        for t, (a, b) in enumerate(zip(i, j)) if same[t]]
    stability['n_stable_partial_edges'] = int(same.sum())
    stability['n_stable_partial_and_precision_edges'] = sum(e['precision_support_same_sign'] for e in stability['stable_partial_edges'])
    stability['mean_differential_edges'] = float(np.mean([f['n_differential_precision_edges'] for f in folds]))
    stability['mean_active_system_blocks'] = float(np.mean([f['n_active_system_blocks'] for f in folds]))
    active = [{(z['system_a'], z['system_b']) for z in f['system_blocks']
               if z['n_nonzero_edges'] > 0} for f in folds]
    block_j = [len(a & b) / len(a | b) for i, a in enumerate(active)
               for b in active[:i] if a | b]
    stability['mean_pairwise_active_block_jaccard'] = float(np.mean(block_j)) if block_j else None
    keys = set().union(*(set((z['system_a'], z['system_b']) for z in f['system_blocks']) for f in folds))
    stability['system_block_selection_counts'] = [
        {'system_a': a, 'system_b': b, 'active_folds': sum((a,b) in x for x in active)}
        for a, b in sorted(keys)]
    stability['mean_covariance_condition_numbers'] = np.mean([[z['condition_number'] for z in f['m2_class_covariance_diagnostics']] for f in folds], axis=0).tolist()
    stability['n_admm_calls'] = sum(len(f['admm_history']) for f in folds)
    stability['n_admm_converged'] = sum(z['converged'] for f in folds for z in f['admm_history'])
    stability['n_ecm_converged'] = sum(f['converged'] for f in folds)
    return stability


class NetworkSeverityM3:
    """Bayes classifier using fitted M2 and a training-only context prior.

    Input X is fold-standardized, with NaN for missing laboratory values.
    No test labels or imputed labs are used. Missingness patterns themselves
    are not predictors; the observed-data posterior assumes the mask is
    ignorable for classification given the observed labs and context.
    """
    def __init__(self, prior_C=1.0):
        if not np.isfinite(prior_C) or prior_C <= 0:
            raise ValueError('prior_C must be positive and finite')
        self.prior_C = float(prior_C)
        self.fitted = False

    def fit(self, X, C, y, *, feature_groups=None, m1_config=None, m2_config=None):
        """Fit complete M1 -> M2-V1 -> M3 pipeline on one training fold."""
        self.fitted = False
        x, c, y = ContextGaussianM1._validate(X, C, y)
        m1 = ContextGaussianM1(**(m1_config or {})).fit(x, c, y)
        config = dict(m2_config or {})
        if config.get('lam_group', 0.) != 0.:
            raise ValueError('M3 uses M2-V1 only: lam_group must be zero')
        config['lam_group'] = 0.
        m2 = DifferentialGaussianM2(**config).fit(x, c, y, initializer=m1,
                                                    feature_groups=feature_groups)
        if not m2.converged or not all(z['converged'] for z in m2.admm_history):
            raise RuntimeError('M2/ADMM must converge before M3')
        self.m1, self.m2 = m1, m2
        # Unweighted logistic regression preserves the cohort class prior.
        # The intercept is unpenalized. C is inverse L2 penalty strength.
        self.prior = LogisticRegression(C=self.prior_C, solver='lbfgs',
                                         max_iter=2000, tol=1e-9).fit(c, y)
        if not np.array_equal(self.prior.classes_, [0, 1]) or self.prior.n_iter_.max() >= self.prior.max_iter:
            raise RuntimeError('Context prior logistic regression did not converge')
        self.fitted = True
        return self

    def evidence(self, X, C):
        """Exact log-odds terms for each patient's observed subspace.

        For missing labs, inverse(Sigma[O,O]) is the marginal precision,
        not Theta[O,O]. All terms, including the Gaussian constant, depend
        on the observed mask. Diagonal terms are univariate quadratic terms
        in this expansion, not a separately fitted independent-lab model.
        """
        if not self.fitted:
            raise RuntimeError('Fit M3 first')
        x, c = np.asarray(X, float), np.asarray(C, float)
        r = self.m2.adjust(x, c)
        n = len(r)
        g = self.prior.decision_function(c)
        const, linear, diagonal, cross = (np.zeros(n) for _ in range(4))
        log_density = np.zeros((n, 2))
        for ix, o, _ in patterns(r):
            if not len(o):
                continue
            z = r[np.ix_(ix, o)]
            mu = self.m2.mu[:, o]
            precision, logdet = [], []
            for k in (0, 1):
                v = self.m2.cov[k][np.ix_(o, o)]
                chol = cho_factor(v, lower=True, check_finite=False)
                ld = 2 * np.log(np.diag(chol[0])).sum()
                t = sym(cho_solve(chol, np.eye(len(o)), check_finite=False))
                precision.append(t)
                logdet.append(ld)
                d = z - mu[k]
                log_density[ix, k] = -.5 * (len(o)*np.log(2*np.pi) + ld +
                                             np.einsum('ij,ij->i', d @ t, d))
            t0, t1 = precision
            delta = t1 - t0
            beta = t1 @ mu[1] - t0 @ mu[0]
            const[ix] = .5 * (logdet[0] - logdet[1] +
                              mu[0] @ t0 @ mu[0] - mu[1] @ t1 @ mu[1])
            linear[ix] = z @ beta
            diagonal[ix] = -.5 * ((z*z) @ np.diag(delta))
            off = delta - np.diag(np.diag(delta))
            cross[ix] = -.5 * np.einsum('ij,ij->i', z @ off, z)
        score = g + log_density[:, 1] - log_density[:, 0]
        expanded = g + const + linear + diagonal + cross
        return dict(context=g, gaussian_offset=const, linear=linear,
                    diagonal_quadratic=diagonal, cross_quadratic=cross,
                    log_density=log_density, log_odds=score,
                    expanded_log_odds=expanded, probability=expit(score),
                    n_observed=np.isfinite(r).sum(axis=1))

    def predict_proba(self, X, C):
        e = self.evidence(X, C)
        # Use expit(-score) rather than subtraction in the extreme tail.
        return np.column_stack((expit(-e['log_odds']), e['probability']))


def m3_smoke_fold(train, test, *, m1_config, m2_config, prior_C):
    """Numerical verification only. The test labels are never accessed."""
    start = time.perf_counter()
    m = NetworkSeverityM3(prior_C).fit(train.X, train.C, train.y,
        feature_groups=train.feature_groups, m1_config=m1_config, m2_config=m2_config)
    x, c = test.X, test.C
    if not len(x):
        raise ValueError('Empty test fold')
    e = m.evidence(x, c)
    prob = m.predict_proba(x, c)
    r = m.m2.adjust(x, c)
    if not np.array_equal(np.isfinite(r), test.mask):
        raise RuntimeError('Observed mask changed')
    # Independent scipy reference evaluates each row in its own subspace.
    ref = np.zeros((len(x), 2))
    for i in range(len(x)):
        o = np.flatnonzero(test.mask[i])
        if len(o):
            for k in (0, 1):
                ref[i,k] = multivariate_normal.logpdf(r[i,o], mean=m.m2.mu[k,o],
                              cov=m.m2.cov[k][np.ix_(o,o)], allow_singular=False)
    prior_prob = m.prior.predict_proba(c)
    log_prior = np.column_stack((-np.logaddexp(0., e['context']),
                                 -np.logaddexp(0., -e['context'])))
    log_joint = log_prior + ref
    ref_prob = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
    # Explicit edge case: zero observed labs, one observed lab, full labs.
    # Construct test vectors from model parameters, not extra patients.
    c0 = c[:1].repeat(3, axis=0)
    x0 = m.m2.mu[0] + c0 @ m.m2.B
    x0[0] = np.nan
    x0[1, 1:] = np.nan
    edge = m.evidence(x0, c0)
    # Complete-case coefficients computed from the original full precision.
    z = x0[2] - c0[2] @ m.m2.B
    t0, t1 = m.m2.theta
    mu0, mu1 = m.m2.mu
    full_const = .5*(np.linalg.slogdet(t1)[1]-np.linalg.slogdet(t0)[1]
                     + mu0@t0@mu0 - mu1@t1@mu1)
    full_linear = z @ (t1@mu1 - t0@mu0)
    full_diag = -.5 * np.sum(np.diag(m.m2.delta)*z*z)
    j,l = np.triu_indices(len(z), 1)
    full_cross = -np.sum(m.m2.delta[j,l]*z[j]*z[l])
    full_expected = np.array([full_const, full_linear, full_diag, full_cross])
    full_actual = np.array([edge[k][2] for k in ('gaussian_offset','linear','diagonal_quadratic','cross_quadratic')])
    # Separate row-order test: reversing a batch must not change its values.
    rev = m.predict_proba(x[::-1], c[::-1])[::-1]
    err = dict(log_density_reference_max_abs=float(np.max(np.abs(ref-e['log_density']))),
               decomposition_max_abs=float(np.max(np.abs(e['log_odds']-e['expanded_log_odds']))),
               probability_reference_max_abs=float(np.max(np.abs(prob-ref_prob))),
               probability_row_sum_max_abs=float(np.max(np.abs(prob.sum(axis=1)-1))),
               prior_probability_max_abs=float(np.max(np.abs(expit(e['context'])-prior_prob[:,1]))),
               all_missing_prior_max_abs=float(abs(edge['probability'][0]-m.prior.predict_proba(c0[:1])[0,1])),
               all_missing_lab_terms_max_abs=float(max(abs(edge[k][0]) for k in ('gaussian_offset','linear','diagonal_quadratic','cross_quadratic'))),
               single_observed_cross_abs=float(abs(edge['cross_quadratic'][1])),
               complete_precision_terms_max_abs=float(np.max(np.abs(full_expected-full_actual))),
               reversed_batch_max_abs=float(np.max(np.abs(rev-prob))))
    tol = 1e-7
    if not all(np.isfinite(v) and v <= tol for v in err.values()) or not np.isfinite(prob).all() or not ((prob>=0)&(prob<=1)).all():
        raise FloatingPointError(f'M3 numerical checks failed: {err}')
    return dict(train_n=len(train.X), test_n=len(x),
                train_class_counts=np.bincount(train.y,minlength=2).tolist(),
                n_labs=x.shape[1], n_context=c.shape[1],
                n_complete=int((e['n_observed']==x.shape[1]).sum()),
                n_incomplete=int((e['n_observed']<x.shape[1]).sum()),
                n_all_missing=int((e['n_observed']==0).sum()),
                n_observation_patterns=len(patterns(x)),
                m1_converged=m.m1.converged, m1_iterations=m.m1.n_iter,
                m2_converged=m.m2.converged, m2_iterations=m.m2.n_iter,
                admm_calls=len(m.m2.admm_history),
                admm_converged=sum(z['converged'] for z in m.m2.admm_history),
                covariance_condition_numbers=[cov_stats(v)['condition_number'] for v in m.m2.cov],
                prior_iterations=int(m.prior.n_iter_.max()),
                probability_finite=True, probability_in_unit_interval=True,
                missing_mask_preserved=True, uses_test_labels_for_prediction=False,
                numerical_errors=err, numerical_tolerance=tol,
                # Descriptive aggregates only: no patient-level predictions.
                evidence_mean_abs={k:float(np.mean(np.abs(e[k]))) for k in
                    ('context','gaussian_offset','linear','diagonal_quadratic','cross_quadratic')},
                elapsed_seconds=round(time.perf_counter()-start,3), passed=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file', type=Path, default=None)
    p.add_argument('--sheet', default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient', action='store_true')
    p.add_argument('--output', type=Path, default=Path('m3_summary.json'))
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--ridge', type=float, default=1.)
    p.add_argument('--cov-floor', type=float, default=1e-4)
    p.add_argument('--m1-max-iter', type=int, default=200)
    p.add_argument('--m1-tol', type=float, default=1e-7)
    p.add_argument('--lambda-shared', type=float, default=.04)
    p.add_argument('--lambda-edge', type=float, default=.02)
    p.add_argument('--max-iter', type=int, default=100)
    p.add_argument('--tol', type=float, default=1e-6)
    p.add_argument('--admm-max-iter', type=int, default=4000)
    p.add_argument('--admm-abs-tol', type=float, default=1e-6)
    p.add_argument('--admm-rel-tol', type=float, default=1e-5)
    p.add_argument('--admm-rho', type=float, default=.5)
    p.add_argument('--prior-C', type=float, default=1.)
    args = p.parse_args()
    if not args.confirm_one_row_per_patient:
        p.error('Confirm one row per patient before fitting: --confirm-one-row-per-patient')
    m1_config = dict(ridge=args.ridge, cov_floor=args.cov_floor,
                     max_iter=args.m1_max_iter, tol=args.m1_tol)
    m2_config = dict(ridge=args.ridge, cov_floor=args.cov_floor, lam_shared=args.lambda_shared,
                     lam_edge=args.lambda_edge, max_iter=args.max_iter, tol=args.tol,
                     admm_max_iter=args.admm_max_iter, admm_abs_tol=args.admm_abs_tol,
                     admm_rel_tol=args.admm_rel_tol, admm_rho=args.admm_rho, lam_group=0.)
    report = dict(module='M3', model_version='M2-V1', seed=args.seed,
                  settings={'M1':m1_config, 'M2':m2_config, 'M3':{'prior_C':args.prior_C}},
                  notes=['Fixed parameters, no hyperparameter search or outcome-based performance evaluation.',
                         'Five stratified training/test splits, training-only preprocessing and prior fitting.',
                         'No patient-level probabilities exported; test labels used only to define stratified splits.',
                         'Gaussian mask-specific offset is separate from four evidence terms.',
                         'Missingness assumed ignorable for fitting and classification; mask itself not modeled.',
                         'Evidence magnitudes are descriptive, not incremental predictive value or causal effects.'], folds=[])
    try:
        cohort = load_cohort(args.file, args.sheet, True)
        report.update(n_eligible=len(cohort.y), stage_counts=cohort.audit['stage_counts'],
                      measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False))
        with threadpool_limits(limits=1):
            for f,(tr,te) in enumerate(stratified_splits(cohort.y,5,args.seed),1):
                train,test=cohort.subset(tr),cohort.subset(te)
                prep=FoldPreprocessor(.30).fit(train)
                a,b=prep.transform(train),prep.transform(test)
                z=m3_smoke_fold(a,b,m1_config=m1_config,m2_config=m2_config,prior_C=args.prior_C)
                z.update(fold=f,dropped=prep.dropped)
                report['folds'].append(z)
                print(f"Fold {f}: M1={z['m1_iterations']}, M2={z['m2_iterations']}, "
                      f"complete/incomplete={z['n_complete']}/{z['n_incomplete']}, "
                      f"max numerical error={max(z['numerical_errors'].values()):.3g} | PASS",flush=True)
        fs=report['folds']
        report['summary']=dict(n_folds_passed=len(fs), n_test_total=sum(z['test_n'] for z in fs),
            n_complete_total=sum(z['n_complete'] for z in fs), n_incomplete_total=sum(z['n_incomplete'] for z in fs),
            max_numerical_errors={k:max(z['numerical_errors'][k] for z in fs) for k in fs[0]['numerical_errors']},
            n_admm_calls=sum(z['admm_calls'] for z in fs),n_admm_converged=sum(z['admm_converged'] for z in fs))
        report['status']='PASS_M3_SMOKE_TEST' if len(fs)==5 else 'FAIL_M3_SMOKE_TEST'
    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError,OSError) as ex:
        report['status']='FAIL_M3_SMOKE_TEST'
        report['blocker']=str(ex)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],'| Summary:',args.output.resolve())
    if 'blocker' in report:
        print(report['blocker'])
    if report['status']!='PASS_M3_SMOKE_TEST':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
