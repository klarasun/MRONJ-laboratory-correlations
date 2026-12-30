"""DPN-MRONJ E1 follow-up: network-guided sparse discriminative learning.
Default: python experiment.py --confirm-one-row-per-patient (data quality sensitivity)
Output: experiment_data_quality_summary.json only. Historical metrics unchanged.
--characterization runs the prior clinical characterization.
--biomarker runs the prior clinical biomarker discrimination.
--inference runs the prior formal differential network inference.
--multiclassifier runs the prior six-classifier comparison.
--correlation runs the previous differential correlation experiment.
--tabpfn runs the previous TabPFN comparison.
--network runs the previous network-guided experiment.
--fusion runs the previous fusion/shrinkage experiment; --tuning runs the previous DPN grid; --screening runs original E1.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix, accuracy_score, f1_score,
    brier_score_loss, log_loss)
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from data import SEED, FoldPreprocessor, load_cohort, stratified_splits
from model import (NetworkSeverityM3, sym, floor_cov, patterns, observed_loglik,
                   expected_moments, class_covariances, soft_threshold_offdiag)

M1_CONFIG = dict(ridge=1., cov_floor=1e-4, max_iter=200, tol=1e-7)
M2_CONFIG = dict(ridge=1., cov_floor=1e-4, lam_shared=.04, lam_edge=.02,
    max_iter=100, tol=1e-6, admm_max_iter=4000, admm_abs_tol=1e-6,
    admm_rel_tol=1e-5, admm_rho=.5, lam_group=0.)
PRIOR_C = 1.
FGL_CLASS = .02  # each class penalty; on identical networks sum equals .04
FGL_FUSION = .02
SHRINKAGE = .20
THRESHOLD = .5
N_FOLDS = 5
NAMES = ('Prevalence', 'Logistic Regression', 'Elastic Net Logistic Regression',
    'Random Forest', 'XGBoost', 'SVM-RBF', 'Regularized LDA', 'Regularized QDA',
    'Fused Graphical Lasso + QDA', 'DPN-MRONJ')
EVIDENCE_KEYS = ('context','gaussian_offset','linear','diagonal_quadratic','cross_quadratic')


def fgl_prox(v, rho, lam_class=FGL_CLASS, lam_fusion=FGL_FUSION):
    """Exact prox of sum of class-wise L1 and fused L1 (off-diagonal).
    For two classes: fuse first, then shrink individual entries equally.
    Diagonal entries are not penalized. Full symmetric matrix convention.
    """
    mid = (v[0] + v[1]) / 2
    delta = soft_threshold_offdiag(v[1]-v[0], 2*lam_fusion/rho)
    return np.stack([soft_threshold_offdiag(mid-delta/2, lam_class/rho),
                     soft_threshold_offdiag(mid+delta/2, lam_class/rho)])


def off_l1(a):
    return float(np.abs(a - np.diag(np.diag(a))).sum())


def fgl_penalty(theta):
    return FGL_CLASS*sum(off_l1(t) for t in theta) + FGL_FUSION*off_l1(theta[1]-theta[0])


def fgl_precision_loss(theta, scatter, weights):
    return fgl_penalty(theta) + sum(weights[k]*(np.sum(scatter[k]*theta[k])
        - 2*np.log(np.diag(np.linalg.cholesky(theta[k]))).sum()) for k in (0,1))


def fgl_admm(scatter, weights, initial):
    """Weighted standard two-class fused graphical lasso conditional M-step."""
    p = scatter.shape[1]
    rho = M2_CONFIG['admm_rho']
    z = initial.copy(); u = np.zeros_like(z); t = z.copy()
    for it in range(1, M2_CONFIG['admm_max_iter']+1):
        for k in (0,1):
            w = weights[k]
            h, v = np.linalg.eigh(sym(rho*(z[k]-u[k])-w*scatter[k]))
            root = np.hypot(h, 2*np.sqrt(rho*w))
            e = np.empty_like(h); pos = h >= 0
            e[pos] = (h[pos]+root[pos])/(2*rho)
            e[~pos] = 2*w/(root[~pos]-h[~pos])
            t[k] = sym((v*np.minimum(e, 1/M2_CONFIG['cov_floor']))@v.T)
        old = z.copy(); z = fgl_prox(t+u, rho); u += t-z
        primal = float(np.linalg.norm(t-z)); dual = float(rho*np.linalg.norm(z-old))
        ep = np.sqrt(2*p*p)*M2_CONFIG['admm_abs_tol'] + M2_CONFIG['admm_rel_tol']*max(np.linalg.norm(t),np.linalg.norm(z))
        ed = np.sqrt(2*p*p)*M2_CONFIG['admm_abs_tol'] + M2_CONFIG['admm_rel_tol']*rho*np.linalg.norm(u)
        if primal <= ep and dual <= ed:
            e = np.linalg.eigvalsh(z)
            if e.min()>0 and e.max()<=1/M2_CONFIG['cov_floor']:
                return z, dict(iterations=it, primal=primal, dual=dual,
                               primal_tolerance=float(ep),dual_tolerance=float(ed))
        if it%10==0:
            new = min(2*rho,100.) if primal>10*dual else max(rho/2,1e-4) if dual>10*primal else rho
            if new!=rho:
                u *= rho/new; rho=new
    raise RuntimeError('FGL ADMM did not converge to feasible consensus')


def fit_matched_fgl(train, m1):
    """Same conditional mean/missing-data model and initialization as M2-V1.
    Only replace midpoint L1 with individual class L1, keeping fusion L1.
    Re-estimate all conditional means, context slopes, and precisions.
    """
    x,c,y = train.X,train.C,train.y
    n,p = x.shape
    d = np.column_stack([y==0,y==1,c]).astype(float); q=d.shape[1]
    xs=[x[y==k] for k in (0,1)]; ds=[d[y==k] for k in (0,1)]
    ns=np.bincount(y,minlength=2); weights=ns/n
    groups=[patterns(v) for v in xs]; gram=[v.T@v for v in ds]
    ridge=M2_CONFIG['ridge']; ridge_mat=ridge*np.kron(np.eye(p),np.diag(np.r_[0.,0.,np.ones(q-2)]))
    a=np.vstack([m1.mu,m1.B]); t0=sym(cho_solve(cho_factor(m1.cov,lower=True),np.eye(p)))
    theta=np.stack([t0,t0]); cov=class_covariances(theta)
    def loss(a,theta,cov):
        ll=sum(observed_loglik(xs[k],ds[k]@a,cov[k],groups[k]) for k in (0,1))
        return float((-2*ll+ridge*np.sum(a[2:]**2))/n+fgl_penalty(theta))
    history=[loss(a,theta,cov)]; inner=[]
    for _ in range(M2_CONFIG['max_iter']):
        ex=[]; uncertainty=[]
        for k in (0,1):
            e,v=expected_moments(xs[k],ds[k]@a,cov[k],groups[k],np.full(ns[k],k,int))
            ex.append(e); uncertainty.append(v[k])
        lhs=ridge_mat.copy(); rhs=np.zeros((q,p))
        for k in (0,1):
            lhs+=np.kron(theta[k],gram[k]); rhs+=ds[k].T@ex[k]@theta[k]
        anew=solve(sym(lhs),rhs.ravel(order='F'),assume_a='pos').reshape(q,p,order='F')
        scatter=[]
        for k in (0,1):
            r=ex[k]-ds[k]@anew
            scatter.append(sym((r.T@r+uncertainty[k])/ns[k]))
        scatter=np.stack(scatter)
        tnew,ad=fgl_admm(scatter,weights,theta)
        oldq=fgl_precision_loss(theta,scatter,weights); newq=fgl_precision_loss(tnew,scatter,weights)
        if newq>oldq+1e-8*(1+abs(oldq)):
            raise FloatingPointError('FGL conditional precision objective increased')
        cnew=class_covariances(tnew); new=loss(anew,tnew,cnew); old=history[-1]
        if not np.isfinite(new) or new>old+1e-8*(1+abs(old)):
            raise FloatingPointError('FGL observed penalized objective increased')
        a,theta,cov=anew,tnew,cnew; history.append(new); inner.append(ad)
        if abs(old-new)<=M2_CONFIG['tol']*(1+abs(old)):
            return a[2:],a[:2],cov,dict(converged=True,iterations=len(inner),
                admm_calls=len(inner),admm_converged=len(inner),loss_history=history,
                covariance_condition_numbers=[float(np.linalg.cond(v)) for v in cov])
    raise RuntimeError('FGL ECM did not converge')


def gaussian_prob(x, mu, cov, prior_log_odds):
    """Marginal Gaussian class likelihood; support missing entries as NaN.
    mu is (2,n,p); cov is (2,p,p)."""
    ll=np.zeros((len(x),2))
    for ix,o,_ in patterns(x):
        if not len(o): continue
        for k in (0,1):
            cf=cho_factor(cov[k][np.ix_(o,o)],lower=True)
            d=x[np.ix_(ix,o)]-mu[k][np.ix_(ix,o)]
            ld=2*np.log(np.diag(cf[0])).sum()
            ll[ix,k]=-.5*(len(o)*np.log(2*np.pi)+ld+np.sum(d.T*cho_solve(cf,d.T),axis=0))
    return expit(prior_log_odds+ll[:,1]-ll[:,0])


def regularized_gaussian(z,y,zt,quadratic):
    """Conventional LDA/QDA on imputed labs + encoded context.
    Shrink class/pool ML covariance toward the same pooled diagonal target.
    Empirical class priors; no extra tuning or calibration.
    """
    ns=np.bincount(y,minlength=2); weights=ns/len(y)
    mu=np.stack([z[y==k].mean(axis=0) for k in (0,1)])
    cov=np.stack([((z[y==k]-mu[k]).T@(z[y==k]-mu[k]))/ns[k] for k in (0,1)])
    pooled=np.einsum('k,kij->ij',weights,cov)
    target=np.diag(np.maximum(np.diag(pooled),M2_CONFIG['cov_floor']))
    base=cov if quadratic else np.stack([pooled,pooled])
    cov=np.stack([floor_cov((1-SHRINKAGE)*v+SHRINKAGE*target,M2_CONFIG['cov_floor']) for v in base])
    return gaussian_prob(zt,np.broadcast_to(mu[:,None,:],(2,len(zt),z.shape[1])),cov,np.log(weights[1]/weights[0]))


def metrics(y,p):
    p=np.asarray(p,float); y=np.asarray(y,int)
    if p.shape!=y.shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Invalid probability vector')
    if set(np.unique(y))!={0,1}: raise ValueError('Both classes required in evaluation')
    pred=(p>=THRESHOLD).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(AUROC=float(roc_auc_score(y,p)),AUPRC=float(average_precision_score(y,p)),
        Balanced_Accuracy=float(balanced_accuracy_score(y,pred)),Sensitivity=float(tp/(tp+fn)),
        Specificity=float(tn/(tn+fp)),F1=float(f1_score(y,pred,zero_division=0)),
        Accuracy=float(accuracy_score(y,pred)),Brier=float(brier_score_loss(y,p)),
        Log_Loss=float(log_loss(y,np.clip(p,1e-15,1-1e-15),labels=[0,1])),
        TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))


def parameters(seed):
    return {
        'Prevalence':{'prior':'training fraction of Stage III'},
        'Logistic Regression':{'C':1.,'solver':'lbfgs','max_iter':5000,'tol':1e-7},
        'Elastic Net Logistic Regression':{'C':1.,'solver':'saga','penalty':'elasticnet','l1_ratio':.5,'max_iter':10000,'tol':1e-5,'random_state':seed},
        'Random Forest':{'n_estimators':300,'min_samples_leaf':5,'max_features':'sqrt','random_state':seed,'n_jobs':1},
        'XGBoost':{'n_estimators':200,'max_depth':3,'learning_rate':.05,'min_child_weight':3,'subsample':.8,'colsample_bytree':.8,'reg_lambda':1.,'objective':'binary:logistic','eval_metric':'logloss','tree_method':'hist','random_state':seed,'n_jobs':1},
        'SVM-RBF':{'C':1.,'gamma':'scale','kernel':'rbf','probability':True,'random_state':seed},
        'Regularized LDA':{'shrinkage_to_pooled_diagonal':SHRINKAGE,'cov_floor':M2_CONFIG['cov_floor']},
        'Regularized QDA':{'shrinkage_to_pooled_diagonal':SHRINKAGE,'cov_floor':M2_CONFIG['cov_floor']},
        'Fused Graphical Lasso + QDA':{'class_L1_each':FGL_CLASS,'fusion_L1':FGL_FUSION,'context_missing_matched':True,'M1':M1_CONFIG,'ECM_ADMM_settings':{k:v for k,v in M2_CONFIG.items() if k not in ('lam_shared','lam_edge','lam_group')},'prior_C':PRIOR_C},
        'DPN-MRONJ':{'M1':M1_CONFIG,'M2':M2_CONFIG,'prior_C':PRIOR_C}}


def fit_predict_fold(a,b,seed,xgb_class):
    pars=parameters(seed); probs={}; diagnostics={}; timings={}
    z=np.column_stack([a.X_median,a.C]); zt=np.column_stack([b.X_median,b.C])
    y=a.y
    probs['Prevalence']=np.full(len(zt),np.mean(y)); timings['Prevalence']=0.
    models={
        'Logistic Regression':LogisticRegression(**pars['Logistic Regression']),
        'Elastic Net Logistic Regression':LogisticRegression(**pars['Elastic Net Logistic Regression']),
        'Random Forest':RandomForestClassifier(**pars['Random Forest']),
        'XGBoost':xgb_class(**pars['XGBoost']),
        'SVM-RBF':SVC(**pars['SVM-RBF'])}
    for name,est in models.items():
        start=time.perf_counter(); est.fit(z,y)
        if name in ('Logistic Regression','Elastic Net Logistic Regression') and np.max(est.n_iter_)>=est.max_iter:
            raise RuntimeError(f'{name} did not converge')
        if not np.array_equal(est.classes_,[0,1]): raise ValueError(f'{name}: unexpected class order')
        probs[name]=est.predict_proba(zt)[:,1]; timings[name]=time.perf_counter()-start
    for name,quadratic in [('Regularized LDA',False),('Regularized QDA',True)]:
        start=time.perf_counter(); probs[name]=regularized_gaussian(z,y,zt,quadratic)
        timings[name]=time.perf_counter()-start
    start=time.perf_counter()
    ours=NetworkSeverityM3(prior_C=PRIOR_C).fit(a.X,a.C,y,feature_groups=a.feature_groups,
                                              m1_config=M1_CONFIG,m2_config=M2_CONFIG)
    probs['DPN-MRONJ']=ours.predict_proba(b.X,b.C)[:,1]
    timings['DPN-MRONJ']=time.perf_counter()-start
    diagnostics['DPN-MRONJ']=dict(m1_converged=bool(ours.m1.converged),m2_converged=bool(ours.m2.converged),
        m1_iterations=ours.m1.n_iter,m2_iterations=ours.m2.n_iter,admm_calls=len(ours.m2.admm_history),
        admm_converged=sum(bool(v['converged']) for v in ours.m2.admm_history),
        covariance_condition_numbers=[float(np.linalg.cond(v)) for v in ours.m2.cov])
    start=time.perf_counter()
    B,mu,cov,diag=fit_matched_fgl(a,ours.m1)
    means=mu[:,None,:]+(b.C@B)[None,:,:]
    probs['Fused Graphical Lasso + QDA']=gaussian_prob(b.X,means,cov,ours.prior.decision_function(b.C))
    timings['Fused Graphical Lasso + QDA']=time.perf_counter()-start
    diagnostics['Fused Graphical Lasso + QDA']=diag
    # FGL reuses the identical train-only M1 initializer and prior, so its
    # timing excludes these shared fits; do not use timings for speed claims.
    return probs,diagnostics,{k:round(float(v),4) for k,v in timings.items()}


def evaluate(cohort, seed, xgb_class, report):
    n=len(cohort.y); y=cohort.y; folds=np.full(n,-1,int)
    oof={name:np.full(n,np.nan) for name in NAMES}
    for f,(tr,te) in enumerate(stratified_splits(y,N_FOLDS,seed),1):
        if np.intersect1d(tr,te).size or np.any(folds[te]!=-1): raise RuntimeError('Invalid fold partition')
        prep=FoldPreprocessor(.30).fit(cohort.subset(tr))
        a=prep.transform(cohort.subset(tr)); b=prep.transform(cohort.subset(te))
        probs,diag,timing=fit_predict_fold(a,b,seed,xgb_class)
        if set(probs)!=set(NAMES): raise RuntimeError('Incomplete model comparison')
        fm={name:metrics(b.y,probs[name]) for name in NAMES}
        for name in NAMES: oof[name][te]=probs[name]
        folds[te]=f
        report['folds'].append(dict(fold=f,train_n=len(tr),test_n=len(te),
            train_class_counts=np.bincount(a.y,minlength=2).tolist(),test_class_counts=np.bincount(b.y,minlength=2).tolist(),
            n_labs=len(a.feature_names),n_context=len(a.context_names),dropped=prep.dropped,
            unseen_context=b.unseen_context,metrics=fm,network_diagnostics=diag,elapsed_seconds=timing))
        print(f'Fold {f}/{N_FOLDS} | '+ ' | '.join(f'{name}: AUC={fm[name]["AUROC"]:.3f}' for name in ('Logistic Regression','Regularized QDA','Fused Graphical Lasso + QDA','DPN-MRONJ')),flush=True)
    if np.any(folds<1) or any(not np.isfinite(v).all() for v in oof.values()):
        raise RuntimeError('Every patient must have exactly one out-of-fold prediction per model')
    pooled={name:metrics(y,oof[name]) for name in NAMES}
    scalar_keys=[k for k in pooled[NAMES[0]] if k not in ('TN','FP','FN','TP')]
    fold_stats={name:{k:{'mean':float(np.mean([f['metrics'][name][k] for f in report['folds']])),
                           'sd':float(np.std([f['metrics'][name][k] for f in report['folds']],ddof=1))}
                      for k in scalar_keys} for name in NAMES}
    report['pooled_oof_metrics']=pooled; report['fold_mean_sd']=fold_stats
    report['ranking_by_pooled_AUROC']=sorted(NAMES,key=lambda name:pooled[name]['AUROC'],reverse=True)
    report['ours_minus_baseline']={name:{k:float(pooled['DPN-MRONJ'][k]-pooled[name][k]) for k in scalar_keys}
                                   for name in NAMES if name!='DPN-MRONJ'}
    report['reference']={'stage_III_prevalence':float(np.mean(y)),
        'constant_all_nonsevere_accuracy':float(np.mean(y==0)),
        'constant_score_AUROC':.5,'constant_score_AUPRC':float(np.mean(y))}
    # Randomly reorder aligned arrays; no workbook row numbers, identifiers,
    # raw predictors, model parameters, or individual clinical attributes.
    order=np.random.default_rng(seed+1000).permutation(n)
    report['oof']={'order':'shuffled aligned rows, not source workbook order',
        'y':y[order].tolist(),'fold':folds[order].tolist(),
        'probabilities':{name:oof[name][order].tolist() for name in NAMES}}
    report['status']='PASS_EXPERIMENT_1_SCREENING'
    return report


def screening_main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=None)
    p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_summary.json'))
    p.add_argument('--seed',type=int,default=SEED)
    args=p.parse_args()
    if not args.confirm_one_row_per_patient:
        p.error('Confirm one row per patient: --confirm-one-row-per-patient')
    report=dict(experiment='E1: Predictive Performance Comparison',model_version='M2-V1 + M3',
        seed=args.seed,n_folds=N_FOLDS,threshold=THRESHOLD,parameters=parameters(args.seed),folds=[],
        notes=['Fixed-parameter screening only. No model selection, tuning, ablation, or clinical utility analysis.',
            'Same stratified outer folds and same train-only preprocessing for every model. All patients included.',
            'Class 1 = Stage III, class 0 = Stage I/II. Unweighted fitting; no oversampling.',
            'Conventional LR/EN/RF/XGB/SVM/LDA/QDA use median-filled labs and encoded context. FGL and DPN use the same observed-data Gaussian likelihood and context prior, with no imputation.',
            'Matched FGL is the standard class-wise L1 + fusion precision penalty embedded in the same conditional Gaussian/ECM framework; not a reproduction of a published software implementation. Each class L1=.02, fusion=.02; penalty strengths are not performance-matched.',
            'SVM uses training-only internal probability calibration; no outer-test information or hyperparameter selection.',
            'Pooled out-of-fold AUROC and average precision (AUPRC) are primary screening metrics. Fold SD is descriptive, not a confidence interval. OOF comparisons are paired but not independent validation.',
            'The prevalence baseline predicts the training-fold class fraction; its pooled ranking can differ from a truly constant score because the fractions vary across folds. The theoretical constant-score reference is reported separately.',
            'All threshold-dependent metrics use fixed 0.5; no threshold optimization. Log loss clips probabilities only for numerical stability.',
            'FGL time excludes shared M1 and prior fitting. Timings are troubleshooting only.',
            'Missingness assumed ignorable in Gaussian models; lab measurement timing and patient identity cannot be verified by code. Stage III is contemporaneous, not future progression.',
            'OOF arrays contain binary labels, fold membership and probabilities only; no direct patient identifiers or raw covariates. Keep them in research environment.'],
        versions={'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__})
    try:
        import xgboost
        report['versions']['xgboost']=xgboost.__version__
        cohort=load_cohort(args.file,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],
            binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False),
            patient_id_verified_from_column=cohort.audit.get('patient_id_verified_from_column',False),
            one_row_per_patient_confirmed_by_user=True)
        with threadpool_limits(limits=1):
            evaluate(cohort,args.seed,xgboost.XGBClassifier,report)
    except Exception as exc:
        report['status']='FAIL_EXPERIMENT_1'; report['blocker']=f'{type(exc).__name__}: {exc}'
        if isinstance(exc,ImportError): report['dependency_hint']='pip install xgboost'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    if report['status']!='PASS_EXPERIMENT_1_SCREENING':
        print(report['status'],report.get('blocker',''), '| Summary:',args.output.resolve(),flush=True)
        raise SystemExit(2)
    print('\nPooled out-of-fold performance (fixed-parameter screening):')
    print(f'{"Model":38s} {"AUROC":>7s} {"AUPRC":>7s} {"BalAcc":>7s} {"Sens":>7s} {"Spec":>7s} {"Brier":>7s}')
    for name in report['ranking_by_pooled_AUROC']:
        m=report['pooled_oof_metrics'][name]
        print(f'{name:38s} '+ ' '.join(f'{m[k]:7.3f}' for k in ('AUROC','AUPRC','Balanced_Accuracy','Sensitivity','Specificity','Brier')))
    print(report['status'],'| Summary:',args.output.resolve(),flush=True)

# E1 follow-up: only DPN-MRONJ is fitted; original screening functions above
# remain untouched. Grid is fixed before running the nested evaluation.
from model import ContextGaussianM1, DifferentialGaussianM2

INNER_FOLDS = 3
FIT_GRID = tuple(dict(lam_shared=s, lam_edge=e, ridge=1.)
                 for s in (.02,.04,.08) for e in (.02,.08,.20,.50)) + tuple(
                 dict(lam_shared=.04,lam_edge=e,ridge=r)
                 for r in (5.,20.) for e in (.08,.20))
LAB_WEIGHTS = (1., .5, .25)
ORIGINAL = dict(lam_shared=.04,lam_edge=.02,ridge=1.)


def fit_dpn(a, cfg, m1=None, prior=None):
    """Reuse only training-fold components with identical settings."""
    if m1 is None:
        m1=ContextGaussianM1(**dict(M1_CONFIG,ridge=cfg['ridge'])).fit(a.X,a.C,a.y)
    m2=DifferentialGaussianM2(**dict(M2_CONFIG,**cfg)).fit(
        a.X,a.C,a.y,initializer=m1,feature_groups=a.feature_groups)
    if not m1.converged or not m2.converged or not all(d['converged'] for d in m2.admm_history):
        raise RuntimeError('M1/M2/ADMM did not converge')
    if prior is None:
        prior=LogisticRegression(C=PRIOR_C,solver='lbfgs',max_iter=2000,tol=1e-9).fit(a.C,a.y)
    if prior.n_iter_.max()>=prior.max_iter or not np.array_equal(prior.classes_,[0,1]):
        raise RuntimeError('Context prior failed')
    est=NetworkSeverityM3(prior_C=PRIOR_C)
    est.m1,est.m2,est.prior,est.fitted=m1,m2,prior,True
    return est


def weighted_probability(evidence, weight):
    # weight=1 is the original Bayes classifier (exact original code path).
    # weight<1 is a tempered lab likelihood ratio, not a calibrated posterior.
    if weight==1.:
        return evidence['probability']
    ll=evidence['log_density']
    return expit(evidence['context']+weight*(ll[:,1]-ll[:,0]))


def search_inner(cohort, seed):
    records=[dict(config=dict(cfg),lab_weight=w,inner_metrics=[],errors=[])
             for cfg in FIT_GRID for w in LAB_WEIGHTS]
    for j,(tr,va) in enumerate(stratified_splits(cohort.y,INNER_FOLDS,seed),1):
        prep=FoldPreprocessor(.30).fit(cohort.subset(tr))
        a,b=prep.transform(cohort.subset(tr)),prep.transform(cohort.subset(va))
        prior=LogisticRegression(C=PRIOR_C,solver='lbfgs',max_iter=2000,tol=1e-9).fit(a.C,a.y)
        cache={}
        for i,cfg in enumerate(FIT_GRID):
            rows=records[i*len(LAB_WEIGHTS):(i+1)*len(LAB_WEIGHTS)]
            try:
                r=cfg['ridge']
                if r not in cache:
                    cache[r]=ContextGaussianM1(**dict(M1_CONFIG,ridge=r)).fit(a.X,a.C,a.y)
                est=fit_dpn(a,cfg,cache[r],prior)
                e=est.evidence(b.X,b.C)
                for row in rows:
                    m=metrics(b.y,weighted_probability(e,row['lab_weight']))
                    row['inner_metrics'].append(dict(fold=j,AUROC=m['AUROC'],AUPRC=m['AUPRC'],Brier=m['Brier'],Log_Loss=m['Log_Loss']))
            except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                for row in rows:
                    row['errors'].append(dict(fold=j,error=f'{type(exc).__name__}: {exc}'))
    for row in records:
        row['valid']=len(row['inner_metrics'])==INNER_FOLDS and not row['errors']
        if row['valid']:
            row['mean_inner']={k:float(np.mean([m[k] for m in row['inner_metrics']]))
                               for k in ('AUROC','AUPRC','Brier','Log_Loss')}
    def rank(row):
        return (-row['mean_inner']['AUROC'],row['mean_inner']['Log_Loss'],
                -row['lab_weight'],row['config']['lam_shared'],row['config']['lam_edge'],row['config']['ridge'])
    valid=[r for r in records if r['valid']]
    pure=sorted([r for r in valid if r['lab_weight']==1.],key=rank)
    if not pure: raise RuntimeError('No original-form DPN candidate succeeded in all inner folds')
    return pure[0],sorted(valid,key=rank)[0],records


def tune(cohort, seed, report):
    names=('DPN-MRONJ original','DPN-MRONJ tuned Bayes','DPN-MRONJ tuned weighted')
    y=cohort.y; n=len(y); folds=np.full(n,-1,int)
    oof={k:np.full(n,np.nan) for k in names}
    for f,(tr,te) in enumerate(stratified_splits(y,N_FOLDS,seed),1):
        if np.any(folds[te]!=-1) or np.intersect1d(tr,te).size: raise RuntimeError('Invalid split')
        train,test=cohort.subset(tr),cohort.subset(te)
        pure,best,records=search_inner(train,seed+f)
        prep=FoldPreprocessor(.30).fit(train); a,b=prep.transform(train),prep.transform(test)
        choices=[dict(config=ORIGINAL,lab_weight=1.),pure,best]
        cache={}; fm={}; diag={}
        for name,choice in zip(names,choices):
            cfg=choice['config']; key=tuple(sorted(cfg.items()))
            if key not in cache: cache[key]=fit_dpn(a,cfg)
            est=cache[key]
            prob=weighted_probability(est.evidence(b.X,b.C),choice['lab_weight'])
            oof[name][te]=prob; fm[name]=metrics(b.y,prob)
            delta=est.m2.delta; upper=np.triu_indices(delta.shape[0],1)
            diag[name]=dict(config=cfg,lab_weight=choice['lab_weight'],
                m1_iterations=est.m1.n_iter,m2_iterations=est.m2.n_iter,
                differential_edges=int((np.abs(delta[upper])>1e-6).sum()),
                covariance_condition_numbers=[float(np.linalg.cond(v)) for v in est.m2.cov])
        folds[te]=f
        report['folds'].append(dict(fold=f,train_n=len(tr),test_n=len(te),
            selected_pure=pure,selected_weighted=best,inner_candidates=records,
            metrics=fm,network_diagnostics=diag))
        print(f'Fold {f}/{N_FOLDS}: '+ ' | '.join(f'{name}: AUROC={fm[name]["AUROC"]:.3f}' for name in names),flush=True)
    if np.any(folds<1) or any(not np.isfinite(v).all() for v in oof.values()): raise RuntimeError('Incomplete OOF')
    report['pooled_oof_metrics']={k:metrics(y,v) for k,v in oof.items()}
    report['fold_mean_sd']={name:{k:dict(mean=float(np.mean([f['metrics'][name][k] for f in report['folds']])),
        sd=float(np.std([f['metrics'][name][k] for f in report['folds']],ddof=1)))
        for k in report['pooled_oof_metrics'][name] if k not in ('TN','FP','FN','TP')} for name in names}
    order=np.random.default_rng(seed+1000).permutation(n)
    report['oof']=dict(order='shuffled aligned rows, not source workbook order',y=y[order].tolist(),
        fold=folds[order].tolist(),probabilities={k:v[order].tolist() for k,v in oof.items()})
    report['status']='PASS_DPN_NESTED_TUNING'


def attach_reference(report,path):
    """Read prior E1, do not retrain or change any baseline. Check alignment."""
    if path is None:
        report['baseline_reference_status']='not supplied; compare with earlier E1 separately'
        return
    ref=json.loads(Path(path).read_text(encoding='utf-8'))
    if ref.get('status')!='PASS_EXPERIMENT_1_SCREENING' or ref.get('seed')!=report['seed'] or ref.get('n_folds')!=N_FOLDS:
        raise ValueError('Reference is not the matching original E1 screening')
    a,b=report['oof'],ref['oof']
    if a['y']!=b['y'] or a['fold']!=b['fold']:
        raise ValueError('Reference OOF labels/folds do not align; not importing baselines')
    err=float(np.max(np.abs(np.array(a['probabilities']['DPN-MRONJ original'])-np.array(b['probabilities']['DPN-MRONJ']))))
    if err>1e-5: raise ValueError(f'Original DPN OOF differs from reference by {err:.4g}; not importing baselines')
    report['baseline_reference_status']='verified matching OOF order and reproduced original DPN'
    report['reference_original_dpn_max_abs_error']=err
    report['unchanged_baseline_metrics']={k:v for k,v in ref['pooled_oof_metrics'].items() if k!='DPN-MRONJ'}
    report['unchanged_baseline_fold_mean_sd']={k:v for k,v in ref['fold_mean_sd'].items() if k!='DPN-MRONJ'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=None); p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_tuned_summary.json'))
    p.add_argument('--reference',type=Path,default=None,help='Existing original E1 JSON; optional, never overwritten')
    p.add_argument('--seed',type=int,default=SEED); args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient: --confirm-one-row-per-patient')
    ref=args.reference
    if ref is None and Path('experiment_summary.json').is_file(): ref=Path('experiment_summary.json')
    if ref is not None and ref.resolve()==args.output.resolve(): p.error('Output must not overwrite original E1 reference')
    report=dict(experiment='E1 follow-up: DPN-only nested tuning',model_version='M2-V1 + M3',seed=args.seed,
        n_folds=N_FOLDS,inner_folds=INNER_FOLDS,threshold=THRESHOLD,fit_grid=list(FIT_GRID),
        lab_weights=list(LAB_WEIGHTS),fixed_M1=M1_CONFIG,fixed_M2=M2_CONFIG,prior_C=PRIOR_C,folds=[],
        notes=['No baseline training or modification. Original screening code is retained with --screening.',
        'Select each candidate by mean inner-fold AUROC, then lower inner log loss. No outer test data used to fit/select parameters.',
        'All preprocessing refitted in each inner training fold; selected configurations refitted on full outer training fold.',
        'Bayes branch restricts lab weight to 1; weighted branch includes 1, 0.5, 0.25. Weight below 1 is a tempered likelihood ratio, not an exact Bayes posterior or validated calibrated risk.',
        'Outer folds were previously examined in E1; this is exploratory follow-up, not independent confirmation. Do not select a final branch using outer performance and call it unbiased.',
        'Threshold remains 0.5; no threshold optimization. No oversampling, feature selection based on outcomes, or system-level penalty.',
        'Measurement timing unverified; contemporaneous severity classification only.'])
    try:
        cohort=load_cohort(args.file,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],
            measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False))
        with threadpool_limits(limits=1): tune(cohort,args.seed,report)
        try: attach_reference(report,ref)
        except (OSError,ValueError,KeyError,TypeError) as exc:
            report['baseline_reference_status']=f'not imported: {exc}'
    except Exception as exc:
        report['status']='FAIL_DPN_NESTED_TUNING';report['blocker']=f'{type(exc).__name__}: {exc}'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status']!='PASS_DPN_NESTED_TUNING': raise SystemExit(2)
    for name,m in report['pooled_oof_metrics'].items():
        print(name, ' | '.join(f'{k}={m[k]:.4f}' for k in ('AUROC','AUPRC','Balanced_Accuracy','Brier')),flush=True)

# E1 follow-up 2: fixed original V1 network, post-fit covariance shrinkage
# and strictly nested, cross-fitted discriminative evidence fusion.
from copy import copy

GAMMAS = (0., .25, .5, .75, .9, 1.)
FUSION_CS = (.01, .1, 1., 10.)
META_FOLDS = 3
FUSION_NAMES = ('DPN-MRONJ original', 'DPN Evidence Fusion',
                'DPN Covariance Shrinkage', 'DPN Fusion + Shrinkage')


def shrink_evidence(est, x, c, weights, gamma):
    """Post-fit SPD covariance interpolation; do not mutate the fitted M2.

    B and class means remain fixed. Recompute marginal precision in each
    observed subspace using the existing M3 implementation. Gamma=1
    gives a shared covariance, not a newly refitted M1 model.
    """
    if gamma == 0.:
        return est.evidence(x, c)
    if not 0. <= gamma <= 1.:
        raise ValueError('gamma outside [0,1]')
    pooled = sym(np.einsum('k,kij->ij', weights, est.m2.cov))
    view = copy(est); view.m2 = copy(est.m2)
    view.m2.cov = np.stack([sym((1.-gamma)*v + gamma*pooled) for v in est.m2.cov])
    e = view.evidence(x, c)
    if gamma == 1.:
        if max(np.max(np.abs(e[k]), initial=0.) for k in EVIDENCE_KEYS[-2:]) > 1e-9:
            raise RuntimeError('Shared-covariance endpoint has quadratic evidence')
    if np.max(np.abs(e['log_odds']-e['expanded_log_odds']), initial=0.) > 1e-7:
        raise RuntimeError('Evidence decomposition mismatch after shrinkage')
    return e


def evidence_matrix(e):
    z=np.column_stack([e[k] for k in EVIDENCE_KEYS])
    if not np.isfinite(z).all(): raise ValueError('Nonfinite fusion evidence')
    return z


def evidence_fit_predict(train, test):
    """One network fit, all gamma values; only train labels enter fitting."""
    prep=FoldPreprocessor(.30).fit(train)
    a,b=prep.transform(train),prep.transform(test)
    est=fit_dpn(a,ORIGINAL)
    weights=np.bincount(a.y,minlength=2)/len(a.y)
    z={}; prob={}
    for gamma in GAMMAS:
        e=shrink_evidence(est,b.X,b.C,weights,gamma)
        z[gamma]=evidence_matrix(e); prob[gamma]=e['probability']
    if np.max(np.abs(prob[0.]-est.predict_proba(b.X,b.C)[:,1]),initial=0.)>1e-12:
        raise RuntimeError('Original prediction path changed')
    return z,prob,est


def crossfit_evidence(cohort, seed, folds=META_FOLDS):
    """Each row predicted by preprocessing/network fitted without that row."""
    n=len(cohort.y); seen=np.zeros(n,int)
    z={g:np.full((n,len(EVIDENCE_KEYS)),np.nan) for g in GAMMAS}
    for tr,va in stratified_splits(cohort.y,folds,seed):
        if np.intersect1d(tr,va).size or np.any(seen[va]): raise RuntimeError('Invalid crossfit split')
        pred,_,_=evidence_fit_predict(cohort.subset(tr),cohort.subset(va))
        for g in GAMMAS: z[g][va]=pred[g]
        seen[va]+=1
    if np.any(seen!=1) or any(not np.isfinite(v).all() for v in z.values()):
        raise RuntimeError('Incomplete cross-fitted evidence')
    return z


def fit_fusion(z,y,C):
    """Ridge logistic fusion. Scale using only its own cross-fitted training rows.

    A unit scale floor prevents near-constant evidence (notably gamma=1)
    from being amplified. Signed weights are allowed; intercept unpenalized.
    """
    center=z.mean(axis=0); scale=np.maximum(z.std(axis=0),1.)
    lr=LogisticRegression(C=C,solver='lbfgs',max_iter=2000,tol=1e-9).fit((z-center)/scale,y)
    if lr.n_iter_.max()>=lr.max_iter or not np.array_equal(lr.classes_,[0,1]):
        raise RuntimeError('Fusion logistic regression did not converge')
    return lr,center,scale


def fusion_prob(fit,z):
    lr,center,scale=fit
    return lr.predict_proba((z-center)/scale)[:,1]


def fusion_params(fit):
    lr,center,scale=fit
    w=lr.coef_[0]/scale
    return dict(weights=dict(zip(EVIDENCE_KEYS,w.tolist())),
                intercept=float(lr.intercept_[0]-w@center),
                training_evidence_mean=center.tolist(),training_evidence_scale=scale.tolist())


def fusion_search(train,seed):
    """Strict nested selection: inner-validation labels do not enter any
    base network OR fusion training, including via cross-fitted meta-features.
    Reuse inner validation evidence for final outer-training crossfit.
    """
    candidates=[dict(gamma=g,C=None,inner=[]) for g in GAMMAS]+[
        dict(gamma=g,C=C,inner=[]) for g in GAMMAS for C in FUSION_CS]
    n=len(train.y); seen=np.zeros(n,int)
    outer_meta={g:np.full((n,len(EVIDENCE_KEYS)),np.nan) for g in GAMMAS}
    for j,(tr,va) in enumerate(stratified_splits(train.y,INNER_FOLDS,seed),1):
        inner_train,inner_val=train.subset(tr),train.subset(va)
        # Meta training is itself cross-fitted wholly within inner_train.
        meta=crossfit_evidence(inner_train,seed+100+j)
        val_z,val_p,_=evidence_fit_predict(inner_train,inner_val)
        if np.any(seen[va]) or np.intersect1d(tr,va).size: raise RuntimeError('Invalid inner split')
        for g in GAMMAS: outer_meta[g][va]=val_z[g]
        seen[va]+=1
        for row in candidates:
            g,C=row['gamma'],row['C']
            p=val_p[g] if C is None else fusion_prob(fit_fusion(meta[g],inner_train.y,C),val_z[g])
            m=metrics(inner_val.y,p)
            row['inner'].append(dict(fold=j,**{k:m[k] for k in ('AUROC','AUPRC','Brier','Log_Loss')}))
    if np.any(seen!=1) or any(not np.isfinite(v).all() for v in outer_meta.values()):
        raise RuntimeError('Incomplete outer-training crossfit')
    for row in candidates:
        row['mean_inner']={k:float(np.mean([m[k] for m in row['inner']])) for k in ('AUROC','AUPRC','Brier','Log_Loss')}
    def rank(r):
        return (-r['mean_inner']['AUROC'],r['mean_inner']['Log_Loss'],r['C'] or 0.,r['gamma'])
    # Shrinkage-only includes gamma=0; combined requires actual shrinkage.
    selected={FUSION_NAMES[1]:min((r for r in candidates if r['gamma']==0 and r['C'] is not None),key=rank),
              FUSION_NAMES[2]:min((r for r in candidates if r['C'] is None),key=rank),
              FUSION_NAMES[3]:min((r for r in candidates if r['gamma']>0 and r['C'] is not None),key=rank)}
    return selected,outer_meta,candidates


def fusion_evaluate(cohort,seed,report):
    y=cohort.y; n=len(y); folds=np.full(n,-1,int)
    oof={name:np.full(n,np.nan) for name in FUSION_NAMES}
    for f,(tr,te) in enumerate(stratified_splits(y,N_FOLDS,seed),1):
        if np.any(folds[te]!=-1) or np.intersect1d(tr,te).size: raise RuntimeError('Invalid outer split')
        train,test=cohort.subset(tr),cohort.subset(te)
        selected,meta,records=fusion_search(train,seed+f)
        z,p,est=evidence_fit_predict(train,test)
        fm={}; diag={}; predictions={FUSION_NAMES[0]:p[0.]}
        for name,row in selected.items():
            g,C=row['gamma'],row['C']
            if C is None:
                predictions[name]=p[g]
            else:
                fit=fit_fusion(meta[g],train.y,C)
                predictions[name]=fusion_prob(fit,z[g]); diag[name]=fusion_params(fit)
            diag.setdefault(name,{})['gamma']=g
            diag[name]['C']=C
            diag[name]['test_mean_abs_unweighted_evidence']=dict(zip(EVIDENCE_KEYS,np.abs(z[g]).mean(axis=0).tolist()))
        for name,pred in predictions.items():
            oof[name][te]=pred; fm[name]=metrics(test.y,pred)
        folds[te]=f
        weights=np.bincount(train.y,minlength=2)/len(train.y)
        pooled=np.einsum('k,kij->ij',weights,est.m2.cov)
        covdiag={str(g):{'covariance_difference_frobenius':float(np.linalg.norm((1-g)*(est.m2.cov[1]-est.m2.cov[0]))),
                         'covariance_condition_numbers':[float(np.linalg.cond((1-g)*v+g*pooled)) for v in est.m2.cov]} for g in GAMMAS}
        report['folds'].append(dict(fold=f,train_n=len(tr),test_n=len(te),selected=selected,inner_candidates=records,
            metrics=fm,fusion_diagnostics=diag,covariance_diagnostics=covdiag,
            original_differential_edges=int(np.sum(np.abs(est.m2.delta[np.triu_indices(est.m2.delta.shape[0],1)])>1e-6))))
        print(f'Fold {f}/{N_FOLDS} | '+' | '.join(f'{name}: AUC={fm[name]["AUROC"]:.3f}' for name in FUSION_NAMES),flush=True)
    if np.any(folds<1) or any(not np.isfinite(v).all() for v in oof.values()): raise RuntimeError('Incomplete OOF')
    report['pooled_oof_metrics']={k:metrics(y,v) for k,v in oof.items()}
    report['fold_mean_sd']={name:{k:dict(mean=float(np.mean([f['metrics'][name][k] for f in report['folds']])),sd=float(np.std([f['metrics'][name][k] for f in report['folds']],ddof=1)))
        for k in report['pooled_oof_metrics'][name] if k not in ('TN','FP','FN','TP')} for name in FUSION_NAMES}
    order=np.random.default_rng(seed+1000).permutation(n)
    report['oof']=dict(order='shuffled aligned rows, not source workbook order',y=y[order].tolist(),fold=folds[order].tolist(),probabilities={k:v[order].tolist() for k,v in oof.items()})
    report['status']='PASS_DPN_FUSION_SHRINKAGE'


def attach_fusion_reference(report,path):
    if path is None:
        report['baseline_reference_status']='not supplied; no baseline was refitted'
        return
    ref=json.loads(Path(path).read_text(encoding='utf-8'))
    if ref.get('status')=='PASS_EXPERIMENT_1_SCREENING':
        attach_reference(report,path); return
    if ref.get('status')!='PASS_DPN_NESTED_TUNING' or ref.get('seed')!=report['seed'] or ref.get('n_folds')!=N_FOLDS:
        raise ValueError('Not matching previous DPN tuning report')
    a,b=report['oof'],ref['oof']
    if a['y']!=b['y'] or a['fold']!=b['fold']: raise ValueError('Reference labels/folds not aligned')
    err=float(np.max(np.abs(np.asarray(a['probabilities'][FUSION_NAMES[0]])-np.asarray(b['probabilities'][FUSION_NAMES[0]]))))
    if err>1e-5: raise ValueError(f'Original DPN probabilities differ by {err:.4g}')
    report['reference_original_dpn_max_abs_error']=err
    report['previous_tuned_metrics']={k:v for k,v in ref['pooled_oof_metrics'].items() if k!=FUSION_NAMES[0]}
    report['baseline_reference_status']='verified matching previous DPN tuning; baselines copied if present'
    report['previous_baseline_reference_status']=ref.get('baseline_reference_status')
    for key in ('unchanged_baseline_metrics','unchanged_baseline_fold_mean_sd'):
        if key in ref: report[key]=ref[key]


def fusion_main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=None); p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_fusion_summary.json'))
    p.add_argument('--reference',type=Path,default=None,help='Previous tuning or original E1 JSON; optional')
    p.add_argument('--seed',type=int,default=SEED); args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient: --confirm-one-row-per-patient')
    ref=args.reference
    if ref is None:
        ref=next((Path(v) for v in ('experiment_tuned_summary.json','experiment_summary.json','experiment_summary(1).json') if Path(v).is_file()),None)
    if ref is not None and ref.resolve()==args.output.resolve(): p.error('Output must not overwrite reference')
    report=dict(experiment='E1 follow-up: cross-fitted evidence fusion and covariance shrinkage',model_version='M2-V1 + M3 extensions',seed=args.seed,n_folds=N_FOLDS,inner_folds=INNER_FOLDS,meta_folds=META_FOLDS,threshold=THRESHOLD,
        fixed_network=ORIGINAL,fixed_M1=M1_CONFIG,fixed_M2=M2_CONFIG,prior_C=PRIOR_C,gammas=list(GAMMAS),fusion_C=list(FUSION_CS),evidence_keys=list(EVIDENCE_KEYS),folds=[],
        notes=['Original network settings fixed; no baseline retraining. Prior screening/tuning accessible via flags.',
               'Covariance shrinkage is post-fit, toward class-size-weighted pooled M2 covariance; B and means unchanged; recompute all marginal evidence. Gamma=1 is shared covariance, not a refitted M1.',
               'Fusion uses five signed ridge-logistic evidence coefficients and intercept. Weights are fit on cross-fitted training evidence with scale floor 1. Not exact Bayesian posterior.',
               'For inner selection, fusion training evidence is cross-fitted exclusively inside each inner training split; inner validation labels never enter that training. Final fusion is fit on outer-training inner-OOF evidence, then applied to held-out outer test evidence.',
               'Select by mean inner AUROC then log loss. Fusion-only gamma=0; shrinkage-only allows gamma=0; combined gamma>0, including shared endpoint gamma=1. No threshold optimization.',
               'Previously examined cohort and outer folds: exploratory, not independent validation. Fixed baseline references not fairly tuned. Measurement timing unverified.'])
    try:
        cohort=load_cohort(args.file,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False))
        with threadpool_limits(limits=1): fusion_evaluate(cohort,args.seed,report)
        try: attach_fusion_reference(report,ref)
        except (OSError,ValueError,KeyError,TypeError) as exc: report['baseline_reference_status']=f'not imported: {exc}'
    except Exception as exc:
        report['status']='FAIL_DPN_FUSION_SHRINKAGE';report['blocker']=f'{type(exc).__name__}: {exc}'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status']!='PASS_DPN_FUSION_SHRINKAGE': raise SystemExit(2)
    for name,m in report['pooled_oof_metrics'].items():
        print(name,' | '.join(f'{k}={m[k]:.4f}' for k in ('AUROC','AUPRC','Balanced_Accuracy','Brier')),flush=True)


# E1 follow-up: Network-Guided Sparse Discriminative Learning (V3-C).
# No changes to the original baseline, tuning or fusion functions above.
from scipy.optimize import minimize
from model import partial_correlations

NG_ORIGINAL = FUSION_NAMES[0]
NG_C1 = 'DPN V3-C1 Network Linear + Interaction'
NG_C2 = 'DPN V3-C2 Network Quadratic + Interaction'
NG_C3 = 'DPN V3-C3 Shrunk Network Quadratic + Interaction'
NG_U1 = 'DPN Matched Unguided Linear + Interaction'
NG_U2 = 'DPN Matched Unguided Quadratic + Interaction'
NG_L = 'DPN Matched Linear Main Effects'
NG_Q = 'DPN Matched Quadratic Main Effects'
NG_NAMES = (NG_ORIGINAL, NG_C1, NG_C2, NG_C3, NG_U1, NG_U2, NG_L, NG_Q)
NG_EPS = .02
NG_WEIGHT_BOUNDS = (.25, 4.)
NG_SCALE_FLOOR = .25
NG_INTER_RIDGE = .001
# Objective is average BCE, not sklearn's sum-loss convention. Fixed sparse grid.
NG_GRID = ((5,.1,.02),(10,.1,.02),(20,.1,.02),(40,.1,.02),
    (20,.1,.005),(20,.1,.08),(20,.01,.02),(20,1.,.02),(None,.1,.02))
NG_MAIN_GRID = (.01,.1,1.)
NG_GAMMAS = (0.,.5,.75)


def ng_moments(r, mean, cov):
    """First and second conditional moments under one pooled Gaussian.
    No per-row outcome is needed. Preserve observed coordinates exactly.
    Returns E[r|r_O] and E[rr'|r_O] (not product of imputed means alone).
    """
    r=np.asarray(r,float); mean=np.asarray(mean,float); cov=np.asarray(cov,float)
    n,p=r.shape; ex=np.empty_like(r); exx=np.empty((n,p,p))
    for ix,o,m in patterns(r):
        z=np.broadcast_to(mean,(len(ix),p)).copy(); v=np.zeros((p,p))
        if len(o): z[:,o]=r[np.ix_(ix,o)]
        if len(m):
            if len(o):
                gain=cho_solve(cho_factor(cov[np.ix_(o,o)],lower=True),cov[np.ix_(o,m)]).T
                z[:,m]=mean[m]+(z[:,o]-mean[o])@gain.T
                vm=sym(cov[np.ix_(m,m)]-gain@cov[np.ix_(o,m)])
            else: vm=cov[np.ix_(m,m)]
            v[np.ix_(m,m)]=vm
        ex[ix]=z; exx[ix]=z[:,:,None]*z[:,None,:]+v[None,:,:]
    if not np.isfinite(ex).all() or not np.isfinite(exx).all(): raise FloatingPointError('Invalid conditional moments')
    if not np.array_equal(ex[np.isfinite(r)],r[np.isfinite(r)]): raise RuntimeError('Observed values changed')
    return ex,exx


def ng_raw_features(est, a, b):
    """Pooled residual Gaussian matches total first/second mixture moments.
    Fitted on training labels only, but both train and test rows use identical
    label-free conditional-moment transformation. Gamma affects network prior
    only, not these features; this isolates the network shrinkage comparison.
    """
    w=np.bincount(a.y,minlength=2)/len(a.y); mu=w@est.m2.mu
    within=sym(np.einsum('k,kij->ij',w,est.m2.cov))
    centered=est.m2.mu-mu
    total=sym(within+centered.T@(w[:,None]*centered))
    ij=np.triu_indices(len(mu),1)
    def transform(d):
        ex,exx=ng_moments(est.m2.adjust(d.X,d.C),mu,total)
        return (np.column_stack([d.C,ex]),np.diagonal(exx,axis1=1,axis2=2),exx[:,ij[0],ij[1]])
    fa,fb=transform(a),transform(b)
    scores={}
    for g in NG_GAMMAS:
        cov=np.stack([sym((1-g)*v+g*within) for v in est.m2.cov])
        theta=np.stack([sym(cho_solve(cho_factor(v,lower=True),np.eye(len(mu)))) for v in cov])
        pr=partial_correlations(theta)
        scores[g]=np.abs((pr[1]-pr[0])[ij])
    return fa,fb,scores,ij


def ng_scale(train,test):
    mean=train.mean(axis=0); scale=np.maximum(train.std(axis=0),NG_SCALE_FLOOR)
    return (train-mean)/scale,(test-mean)/scale,mean,scale


def ng_fit(x,z,y,ridge,lam,weights):
    """Convex ridge-main / adaptive L1-interaction logistic regression.
    Split omega=u-v, u,v>=0, solve exact convex objective by L-BFGS-B.
    Small fixed interaction ridge improves conditioning. Check KKT on unsplit
    coefficients rather than trusting solver termination alone.
    """
    x=np.asarray(x,float); z=np.asarray(z,float); y=np.asarray(y,float); weights=np.asarray(weights,float)
    n,d=x.shape; k=z.shape[1]; penalty=lam*weights
    if len(weights)!=k or (weights<=0).any() or not np.isfinite(x).all() or not np.isfinite(z).all(): raise ValueError('Invalid discriminative inputs')
    def smooth(b,w):
        s=b[0]+x@b[1:]+z@w; err=expit(s)-y
        loss=np.mean(np.logaddexp(0.,s)-y*s)+.5*ridge*np.dot(b[1:],b[1:])+.5*NG_INTER_RIDGE*np.dot(w,w)
        gb=np.r_[err.mean(),x.T@err/n+ridge*b[1:]]
        gw=z.T@err/n+NG_INTER_RIDGE*w
        return loss,gb,gw
    def objective(t):
        b=t[:d+1]; u=t[d+1:d+1+k]; v=t[d+1+k:]; w=u-v
        loss,gb,gw=smooth(b,w)
        return loss+penalty@(u+v),np.r_[gb,gw+penalty,-gw+penalty]
    t0=np.zeros(d+1+2*k); rate=y.mean(); t0[0]=np.log(rate/(1-rate))
    bounds=[(None,None)]*(d+1)+[(0.,None)]*(2*k)
    sol=minimize(objective,t0,jac=True,method='L-BFGS-B',bounds=bounds,
                 options={'maxiter':1500,'ftol':1e-13,'gtol':1e-8,'maxls':50,'maxcor':20})
    b=sol.x[:d+1]; w=sol.x[d+1:d+1+k]-sol.x[d+1+k:]
    loss,gb,gw=smooth(b,w)
    active=np.abs(w)>1e-7
    kr=np.where(active,np.abs(gw+penalty*np.sign(w)),np.maximum(np.abs(gw)-penalty,0.))
    kkt=float(max(np.max(np.abs(gb),initial=0.),np.max(kr,initial=0.)))
    if not np.isfinite(sol.fun) or kkt>5e-5: raise RuntimeError(f'NG optimizer KKT={kkt:.3g}; {sol.message}')
    return b,w,dict(kkt=kkt,iterations=int(sol.nit),solver_success=bool(sol.success),objective=float(loss+penalty@np.abs(w)))


def ng_prepare(train,test):
    prep=FoldPreprocessor(.30).fit(train); a,b=prep.transform(train),prep.transform(test)
    est=fit_dpn(a,ORIGINAL); fa,fb,scores,ij=ng_raw_features(est,a,b)
    base={}
    for q in (False,True):
        xa=np.column_stack(fa[:2]) if q else fa[0]; xb=np.column_stack(fb[:2]) if q else fb[0]
        base[q]=ng_scale(xa,xb)
    za,zb,zm,zs=ng_scale(fa[2],fb[2]); empty=np.empty((len(a.y),0))
    # Matched unguided comparator: supervised rank via residual association
    # after a fixed main-effects fit, no differential network scores.
    unguided={}
    for q in (False,True):
        xa=base[q][0]; coef,_,_=ng_fit(xa,empty,a.y,.1,0.,np.empty(0))
        unguided[q]=np.abs(za.T@(a.y-expit(coef[0]+xa@coef[1:]))/len(a.y))
    return dict(a=a,b=b,est=est,base=base,za=za,zb=zb,zm=zm,zs=zs,ij=ij,scores=scores,unguided=unguided,dropped=prep.dropped)


def ng_candidates():
    rows=[]
    for name,q,guide,gs in ((NG_C1,False,True,(0.,)),(NG_C2,True,True,(0.,)),(NG_C3,True,True,(.5,.75)),(NG_U1,False,False,(0.,)),(NG_U2,True,False,(0.,))):
        for g in gs:
            for k,r,l in NG_GRID:
                rows.append(dict(name=name,quadratic=q,guided=guide,gamma=g,K=k,ridge=r,interaction_l1=l,inner=[]))
    for name,q in ((NG_L,False),(NG_Q,True)):
        for r in NG_MAIN_GRID:
            rows.append(dict(name=name,quadratic=q,guided=False,gamma=0.,K=0,ridge=r,interaction_l1=0.,inner=[]))
    return rows


def ng_predict(pack,cfg,details=False):
    q=cfg['quadratic']; guided=cfg['guided']; g=cfg['gamma']; k=cfg['K']
    xa,xb,xm,xs=pack['base'][q]; za,zb=pack['za'],pack['zb']
    score=pack['scores'][g] if guided else pack['unguided'][q]
    idx=np.argsort(-score,kind='stable')[:len(score) if k is None else k]
    # Normalize over ALL possible edges before candidate selection, so same
    # edge has same weight at different K. For K=all, uniform vs adaptive
    # weighting is the only difference between the matched models.
    raw=1/(score+NG_EPS)
    weights=np.clip(raw/np.median(raw),*NG_WEIGHT_BOUNDS)[idx] if guided and len(raw) else np.ones(len(idx))
    coef,w,diag=ng_fit(xa,za[:,idx],pack['a'].y,cfg['ridge'],cfg['interaction_l1'],weights)
    pred=expit(coef[0]+xb@coef[1:]+zb[:,idx]@w)
    if not details: return pred,diag
    labs=pack['a'].feature_names; ii,jj=pack['ij']; active=np.abs(w)>1e-6
    edges=[dict(a=labs[ii[t]],b=labs[jj[t]],network_abs_delta_partial=float(pack['scores'][g][t]),
                ranking_score=float(score[t]),penalty_weight=float(weights[j]),standardized_coef=float(w[j]),
                raw_moment_coef=float(w[j]/pack['zs'][t])) for j,t in enumerate(idx) if active[j]]
    names=list(pack['a'].context_names)+list(labs)+([f'{s}^2' for s in labs] if q else [])
    diag.update(candidate_edges=len(idx),active_edges=int(active.sum()),selected_interactions=edges,
                main_effects=dict(zip(names,(coef[1:]/xs).tolist())),
                raw_moment_intercept=float(coef[0]-np.dot(coef[1:]/xs,xm)-np.dot(w/pack['zs'][idx],pack['zm'][idx])),
                network_score_max=float(np.max(pack['scores'][g],initial=0.)),
                interaction_penalty_weight_range=[float(weights.min()),float(weights.max())] if len(weights) else None)
    return pred,diag


def ng_evaluate(cohort,seed,report):
    y=cohort.y; n=len(y); folds=np.full(n,-1,int); oof={name:np.full(n,np.nan) for name in NG_NAMES}
    for f,(tr,te) in enumerate(stratified_splits(y,N_FOLDS,seed),1):
        train,test=cohort.subset(tr),cohort.subset(te); candidates=ng_candidates()
        for j,(it,iv) in enumerate(stratified_splits(train.y,INNER_FOLDS,seed+f),1):
            if np.intersect1d(it,iv).size: raise RuntimeError('Inner leakage')
            pack=ng_prepare(train.subset(it),train.subset(iv))
            for row in candidates:
                pred,diag=ng_predict(pack,row); m=metrics(pack['b'].y,pred)
                row['inner'].append(dict(fold=j,**{k:m[k] for k in ('AUROC','AUPRC','Brier','Log_Loss')},kkt=diag['kkt']))
        for row in candidates:
            row['mean_inner']={k:float(np.mean([r[k] for r in row['inner']])) for k in ('AUROC','AUPRC','Brier','Log_Loss')}
        def rank(r): return (-r['mean_inner']['AUROC'],r['mean_inner']['Log_Loss'],r['K'] if r['K'] is not None else 100000)
        selected={name:min((r for r in candidates if r['name']==name),key=rank) for name in NG_NAMES[1:]}
        if np.any(folds[te]!=-1) or np.intersect1d(tr,te).size: raise RuntimeError('Outer leakage')
        pack=ng_prepare(train,test); orig=pack['est'].predict_proba(pack['b'].X,pack['b'].C)[:,1]
        preds={NG_ORIGINAL:orig}; diag={}
        for name,row in selected.items(): preds[name],diag[name]=ng_predict(pack,row,True)
        fm={}
        for name,pred in preds.items(): oof[name][te]=pred; fm[name]=metrics(test.y,pred)
        folds[te]=f
        report['folds'].append(dict(fold=f,train_n=len(tr),test_n=len(te),selected=selected,inner_candidates=candidates,
            metrics=fm,diagnostics=diag,dropped=pack['dropped'],n_labs=len(pack['a'].feature_names),
            network_converged=bool(pack['est'].m2.converged)))
        print(f'Fold {f}/{N_FOLDS} | '+' | '.join(f'{k}: {v["AUROC"]:.3f}' for k,v in fm.items()),flush=True)
    if np.any(folds<1) or any(not np.isfinite(p).all() for p in oof.values()): raise RuntimeError('Incomplete OOF')
    report['pooled_oof_metrics']={k:metrics(y,v) for k,v in oof.items()}
    report['fold_mean_sd']={name:{k:dict(mean=float(np.mean([f['metrics'][name][k] for f in report['folds']])),sd=float(np.std([f['metrics'][name][k] for f in report['folds']],ddof=1))) for k in report['pooled_oof_metrics'][name] if k not in ('TN','FP','FN','TP')} for name in NG_NAMES}
    order=np.random.default_rng(seed+1000).permutation(n)
    report['oof']=dict(order='shuffled aligned rows, not source workbook order',y=y[order].tolist(),fold=folds[order].tolist(),probabilities={k:v[order].tolist() for k,v in oof.items()})
    report['status']='PASS_DPN_NETWORK_GUIDED'


def ng_attach_reference(report,path):
    if path is None:
        report['baseline_reference_status']='not supplied; no baseline was refitted'; return
    ref=json.loads(Path(path).read_text(encoding='utf-8'))
    if ref.get('status')!='PASS_DPN_FUSION_SHRINKAGE':
        attach_fusion_reference(report,path); return
    if ref.get('seed')!=report['seed'] or ref.get('n_folds')!=N_FOLDS: raise ValueError('Reference seed/fold mismatch')
    a,b=report['oof'],ref['oof']
    if a['y']!=b['y'] or a['fold']!=b['fold']: raise ValueError('Reference labels/folds not aligned')
    err=float(np.max(np.abs(np.asarray(a['probabilities'][NG_ORIGINAL])-np.asarray(b['probabilities'][NG_ORIGINAL]))))
    if err>1e-5: raise ValueError(f'Original DPN probability mismatch: {err:.4g}')
    report['reference_original_dpn_max_abs_error']=err
    report['previous_fusion_metrics']={k:v for k,v in ref['pooled_oof_metrics'].items() if k!=NG_ORIGINAL}
    for key in ('unchanged_baseline_metrics','unchanged_baseline_fold_mean_sd','previous_tuned_metrics'):
        if key in ref: report[key]=ref[key]
    report['baseline_reference_status']='verified matching fusion report; historical metrics copied without refitting'


def ng_main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=None); p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_network_summary.json'))
    p.add_argument('--reference',type=Path,default=None,help='Previous fusion/tuning/screening JSON; optional')
    p.add_argument('--seed',type=int,default=SEED); args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient: --confirm-one-row-per-patient')
    ref=args.reference
    if ref is None: ref=next((Path(v) for v in ('experiment_fusion_summary.json','experiment_tuned_summary.json','experiment_summary.json','experiment_summary(1).json') if Path(v).is_file()),None)
    if ref is not None and ref.resolve()==args.output.resolve(): p.error('Output must not overwrite reference')
    report=dict(experiment='E1 follow-up: network-guided sparse discriminative learning',model_version='M2-V1 + V3-C',seed=args.seed,n_folds=N_FOLDS,inner_folds=INNER_FOLDS,threshold=THRESHOLD,
        fixed_M1=M1_CONFIG,fixed_M2=M2_CONFIG,prior_C=PRIOR_C,grid=[dict(K=k,ridge=r,interaction_l1=l) for k,r,l in NG_GRID],main_grid=list(NG_MAIN_GRID),gammas=list(NG_GAMMAS),
        weight_epsilon=NG_EPS,weight_bounds=list(NG_WEIGHT_BOUNDS),feature_scale_floor=NG_SCALE_FLOOR,interaction_ridge=NG_INTER_RIDGE,folds=[],
        notes=['Original baseline functions unchanged, no historical baseline refitting. New matched internal controls are deliberately fitted.',
               'Main effects and individual interaction coefficients learned by average BCE + ridge(main)/2 + weighted L1(interactions) + fixed small interaction ridge/2. Intercept unpenalized. KKT checked.',
               'Candidate network rankings and weights use absolute differences in class partial correlations, derived strictly on each training split. Gamma shrinks covariance toward within-class pooled covariance only for network scoring.',
               'Missing lab features use first/second conditional moments from a single pooled residual Gaussian matching training mixture moments (within plus between covariance); no per-row label is used, including for training transforms. This is a plug-in discriminative approximation, not the original Bayesian likelihood.',
               'Unguided interaction controls use training residual association with outcome after a fixed ridge main-effects fit, same K/ridge/L1 grid and same conditional-moment features, uniform edge weights. K=all isolates weighting at fixed parameters. Main-effects-only controls test incremental interaction value.',
               'Network, preprocessing, moment model, standardization, ranking and classifier all refitted inside each inner training fold. No outer labels used for fitting or selection. No meta-level stacking in V3-C.',
               'Inner selection by mean AUROC then log loss, smaller K for exact ties. K=null means all available edges. Threshold 0.5 unchanged.',
               'Repeatedly examined cohort: exploratory model development, not independent confirmation; fixed historical baselines are not fairly tuned. Timing unverified.'])
    try:
        cohort=load_cohort(args.file,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False))
        with threadpool_limits(limits=1): ng_evaluate(cohort,args.seed,report)
        try: ng_attach_reference(report,ref)
        except (OSError,ValueError,KeyError,TypeError) as exc: report['baseline_reference_status']=f'not imported: {exc}'
    except Exception as exc:
        report['status']='FAIL_DPN_NETWORK_GUIDED'; report['blocker']=f'{type(exc).__name__}: {exc}'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status']!='PASS_DPN_NETWORK_GUIDED': raise SystemExit(2)
    for name,m in report['pooled_oof_metrics'].items(): print(name,' | '.join(f'{k}={m[k]:.4f}' for k in ('AUROC','AUPRC','Balanced_Accuracy','Brier')),flush=True)


# E1 follow-up: fixed-pretrained TabPFN, raw feature set vs knowledge augmentation.
TP_NAMES = ('TabPFN', 'TabPFN + Clinical Knowledge-Guided Features')
TP_VERSION = '2.0.9'
TP_DERIVED = ('NLR','PLR','SII','SIRI','AGR','AST_ALT')


def tp_derived(cohort, skip_cbc=False):
    """Row-local ratios in original measurement scale, not standardized/log values."""
    import pandas as pd
    from data import LAB_SPECS
    raw = cohort.X.copy()
    for name, _, _, logged in LAB_SPECS:
        if logged:
            raw[name] = np.expm1(raw[name])
    def ratio(a,b):
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            z = a / b.where(b > 0)
        return z.where(np.isfinite(z) & (z >= 0))
    out = {}
    if not skip_cbc:
        # Assumption: CBC counts and percentages from same draw, percentages 0-100.
        wbc = raw['WBC']; neut = raw['NEUT#']; plt = raw['PLT']
        lymph = wbc * raw['LYM%'].where(raw['LYM%'].between(0,100)) / 100.
        mono = wbc * raw['MONO%'].where(raw['MONO%'].between(0,100)) / 100.
        out.update(NLR=ratio(neut,lymph), PLR=ratio(plt,lymph),
                   SII=ratio(plt*neut,lymph), SIRI=ratio(neut*mono,lymph))
    out.update(AGR=ratio(raw['ALB'],raw['GLB']),AST_ALT=ratio(raw['AST'],raw['ALT']))
    # Fixed monotone transform for positive right-skewed ratios; no fitted parameters.
    return np.log1p(pd.DataFrame(out,index=cohort.X.index))


def tp_prepare(train,test,skip_cbc=False):
    """Same M0 lab eligibility as historical models, native numerical/category NaNs."""
    pp=FoldPreprocessor(.30).fit(train)
    labs=list(pp.feature_names)
    ctx=['age','sex','underlying_disease','drug_type']
    def base(c):
        columns=[c.X[k].to_numpy(float) for k in labs]
        columns.append(c.C['age'].to_numpy(float))
        for k in ctx[1:]:
            levels=sorted(str(v) for v in train.C[k].dropna().unique())
            mapping={v:j for j,v in enumerate(levels)}
            columns.append(c.C[k].map(mapping).to_numpy(float))
        return np.column_stack(columns)
    a,b=base(train),base(test)
    da,db=tp_derived(train,skip_cbc),tp_derived(test,skip_cbc)
    parents={'NLR':{'NEUT#','WBC','LYM%'},'PLR':{'PLT','WBC','LYM%'},
             'SII':{'PLT','NEUT#','WBC','LYM%'},'SIRI':{'NEUT#','WBC','MONO%','LYM%'},
             'AGR':{'ALB','GLB'},'AST_ALT':{'AST','ALT'}}
    keep=[]; dropped={}
    for k in da:
        s=da[k]; sd=s.std(ddof=0)
        if not parents[k].issubset(labs): dropped[k]='parent_lab_not_eligible'
        elif s.isna().mean()>.30: dropped[k]='training_missing_rate'
        elif not np.isfinite(sd) or sd<1e-10: dropped[k]='training_zero_variance'
        elif any(s.iloc[np.flatnonzero(train.y==g)].count()<2 for g in (0,1)):
            dropped[k]='insufficient_observations_in_training_class'
        else: keep.append(k)
    if not keep: raise ValueError('No eligible clinical knowledge features in training fold')
    a2=np.column_stack([a,da[keep].to_numpy(float)])
    b2=np.column_stack([b,db[keep].to_numpy(float)])
    cat=list(range(len(labs)+1,len(labs)+4))
    if any(np.isinf(x).any() for x in (a,b,a2,b2)): raise ValueError('Infinite features')
    return ((a,b),(a2,b2)),cat,dict(base_features=labs+ctx,derived_features=keep,
        dropped_labs=pp.dropped,dropped_derived=dropped,
        train_missing_derived={k:int(da[k].isna().sum()) for k in da},
        test_missing_derived={k:int(db[k].isna().sum()) for k in db},
        unseen_context={k:int((test.C[k].notna() & ~test.C[k].isin(train.C[k].dropna())).sum()) for k in ctx[1:]})


def tp_evaluate(cohort,seed,report,classifier_factory,skip_cbc=False):
    y=cohort.y; n=len(y); folds=np.full(n,-1,int)
    oof={name:np.full(n,np.nan) for name in TP_NAMES}
    for f,(tr,te) in enumerate(stratified_splits(y,N_FOLDS,seed),1):
        if np.intersect1d(tr,te).size or np.any(folds[te]!=-1): raise RuntimeError('Outer overlap')
        train,test=cohort.subset(tr),cohort.subset(te)
        pairs,cat,diag=tp_prepare(train,test,skip_cbc)
        fm={}; elapsed={}
        for name,(a,b) in zip(TP_NAMES,pairs):
            t=time.perf_counter()
            clf=classifier_factory(cat,seed)
            clf.fit(a,train.y)
            proba=np.asarray(clf.predict_proba(b),float)
            classes=np.asarray(clf.classes_)
            if proba.shape!=(len(te),2) or set(classes)!={0,1} or not np.isfinite(proba).all() or not np.allclose(proba.sum(1),1,atol=1e-5):
                raise ValueError('Invalid TabPFN class probabilities')
            pred=proba[:,int(np.flatnonzero(classes==1)[0])]
            fm[name]=metrics(test.y,pred); oof[name][te]=pred
            elapsed[name]=time.perf_counter()-t
            del clf
        folds[te]=f
        report['folds'].append(dict(fold=f,train_n=len(tr),test_n=len(te),metrics=fm,features=diag,
            elapsed_seconds=elapsed))
        print(f'Fold {f}/{N_FOLDS} | '+' | '.join(f'{k}: AUROC={v["AUROC"]:.4f}' for k,v in fm.items()),flush=True)
    if np.any(folds<1) or any(not np.isfinite(p).all() for p in oof.values()): raise RuntimeError('Incomplete OOF')
    report['pooled_oof_metrics']={k:metrics(y,p) for k,p in oof.items()}
    report['fold_mean_sd']={name:{k:dict(mean=float(np.mean([f['metrics'][name][k] for f in report['folds']])),sd=float(np.std([f['metrics'][name][k] for f in report['folds']],ddof=1))) for k in report['pooled_oof_metrics'][name] if k not in ('TN','FP','FN','TP')} for name in TP_NAMES}
    order=np.random.default_rng(seed+1000).permutation(n)
    report['oof']=dict(order='shuffled aligned rows, not source workbook order',y=y[order].tolist(),fold=folds[order].tolist(),probabilities={k:v[order].tolist() for k,v in oof.items()})
    report['knowledge_minus_raw']={k:report['pooled_oof_metrics'][TP_NAMES[1]][k]-report['pooled_oof_metrics'][TP_NAMES[0]][k] for k in ('AUROC','AUPRC','Balanced_Accuracy','Brier','Log_Loss')}


def tp_attach_reference(report,path):
    if path is None:
        report['baseline_reference_status']='not supplied; historical models not refitted'; return
    ref=json.loads(Path(path).read_text(encoding='utf-8'))
    if ref.get('status') not in ('PASS_DPN_NETWORK_GUIDED','PASS_DPN_FUSION_SHRINKAGE','PASS_DPN_TUNING','PASS_EXPERIMENT_1','PASS_E1','PASS_PREDICTIVE_COMPARISON'):
        raise ValueError('Unrecognized reference status; use experiment_network_summary.json')
    if ref.get('seed')!=report['seed'] or ref.get('n_folds')!=N_FOLDS: raise ValueError('Reference seed/fold mismatch')
    a,b=report['oof'],ref['oof']
    if a['y']!=b['y'] or a['fold']!=b['fold']: raise ValueError('Reference labels/folds not aligned')
    baseline=ref.get('unchanged_baseline_metrics')
    if not baseline: raise ValueError('Reference has no frozen baseline metrics')
    report['unchanged_baseline_metrics']=baseline
    if 'unchanged_baseline_fold_mean_sd' in ref: report['unchanged_baseline_fold_mean_sd']=ref['unchanged_baseline_fold_mean_sd']
    report['previous_network_metrics']=ref['pooled_oof_metrics']
    for key in ('previous_fusion_metrics','previous_tuned_metrics'):
        if key in ref: report[key]=ref[key]
    report['baseline_reference_status']='labels, fold assignments, seed and count aligned; historical metrics copied without refitting; original workbook identity not cryptographically verified'
    best=max((k for k in baseline if k!='Prevalence'),key=lambda k:baseline[k]['AUROC'])
    report['best_historical_baseline']=dict(name=best,AUROC=baseline[best]['AUROC'])
    report['delta_AUROC_vs_best_baseline']={name:m['AUROC']-baseline[best]['AUROC'] for name,m in report['pooled_oof_metrics'].items()}


def tp_main():
    import importlib.metadata as md
    p=argparse.ArgumentParser(description='TabPFN v2 feasibility: original vs clinical knowledge features; no baseline refit')
    p.add_argument('--file',type=Path); p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_tabpfn_summary.json'))
    p.add_argument('--reference',type=Path,default=None)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--n-estimators',type=int,default=4)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--model-path',type=Path,default=None,help='Optional official TabPFN v2 classification checkpoint already downloaded locally')
    p.add_argument('--confirm-cbc-same-draw',action='store_true',help='Record that CBC counts and percentages are from the same draw and units are consistent')
    p.add_argument('--skip-cbc-ratios',action='store_true',help='Use only AGR and AST/ALT if CBC alignment is not appropriate')
    args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient: --confirm-one-row-per-patient')
    if args.n_estimators<1 or args.threads<1: p.error('Positive estimators and threads required')
    ref=args.reference or next((Path(v) for v in ('experiment_network_summary.json','experiment_fusion_summary.json') if Path(v).is_file()),None)
    if ref is not None and ref.resolve()==args.output.resolve(): p.error('Output must not overwrite reference')
    if args.model_path is not None and not args.model_path.is_file(): p.error('Checkpoint path does not exist')
    report=dict(experiment='E1 follow-up: pretrained TabPFN vs clinical knowledge augmentation',model_version='TabPFN v2',seed=args.seed,n_folds=N_FOLDS,threshold=THRESHOLD,
        settings=dict(required_package_version=TP_VERSION,device=args.device,n_estimators=args.n_estimators,threads=args.threads,model_path=args.model_path.name if args.model_path else 'official v2 default',skip_cbc_ratios=args.skip_cbc_ratios,cbc_same_draw_and_units_confirmed=args.confirm_cbc_same_draw),folds=[],
        notes=['Fixed model settings, no tuning, no network fitting, no historical baseline refit.',
               'Original 23 candidate labs retain M0 log1p transforms and train-fold eligibility checks. Age is numeric, sex/disease/drug encoded as nominal with train-only categories; NaNs preserved. TabPFN handles missing values locally.',
               'Knowledge features computed row-wise on recovered raw units, then log1p. Zero denominators, nonfinite results and invalid CBC percentages set to missing. No data-driven thresholds or extra clinical columns.',
               'CBC ratios assume counts/percentages from the same draw, compatible count units, and percentages on 0-100 scale. Unless confirmed, interpret the results as exploratory. AGR and AST/ALT also require matching units and collection context. eGFR and reference-range flags omitted pending unit/reference verification.',
               'No patient data sent to hosted inference services. Initial checkpoint retrieval may require internet.',
               'Repeatedly inspected cohort: exploratory internal evaluation. Historical baselines fixed, not tuned; augmented features not provided to historical baselines. No claim of clinical efficacy.'])
    try:
        version=md.version('tabpfn')
        if version!=TP_VERSION: raise RuntimeError(f'Expected tabpfn=={TP_VERSION}; found {version}. Install pinned version in separate environment.')
        import torch
        from tabpfn import TabPFNClassifier
        torch.set_num_threads(args.threads)
        if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        report['versions']=dict(tabpfn=version,torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,python=platform.python_version())
        cohort=load_cohort(args.file,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False))
        if not args.confirm_cbc_same_draw and not args.skip_cbc_ratios: print('CAUTION: CBC same-draw/units unverified; ratios exploratory.',flush=True)
        def factory(cat,seed):
            kw=dict(device=args.device,n_estimators=args.n_estimators,random_state=seed,categorical_features_indices=cat)
            if args.model_path is not None: kw['model_path']=args.model_path
            return TabPFNClassifier(**kw)
        with threadpool_limits(limits=args.threads): tp_evaluate(cohort,args.seed,report,factory,args.skip_cbc_ratios)
        try: tp_attach_reference(report,ref)
        except (ValueError,KeyError,TypeError,OSError) as exc: report['baseline_reference_status']=f'not imported: {exc}'
        report['status']='PASS_TABPFN_COMPARISON'
    except Exception as exc:
        report['status']='FAIL_TABPFN_COMPARISON'; report['blocker']=f'{type(exc).__name__}: {exc}'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status']!='PASS_TABPFN_COMPARISON': raise SystemExit(2)
    for name,m in report['pooled_oof_metrics'].items(): print(name,' | '.join(f'{k}={m[k]:.4f}' for k in ('AUROC','AUPRC','Balanced_Accuracy','Sensitivity','Brier')),flush=True)

# --- Clinical differential correlation network feasibility ---
DC_K = (5, 10, 20)
DC_COMPONENTS = (1, 2, 3, 5)
DC_INNER = 3
DC_MIN_PAIR = 15
DC_VARIANTS = ('Raw', 'Differential Edges', 'System Network', 'Edges + System Network',
               'Matched Unguided Edges', 'Matched Unguided System')
DC_FAMILIES = ('PLS-DA', 'XGBoost')
DC_NAMES = tuple(f'{f} | {v}' for f in DC_FAMILIES for v in DC_VARIANTS)


def dc_residuals(a, b):
    """Common covariate slopes estimated after removing class-specific intercepts.
    The prediction transform subtracts only the common context term; never b.y.
    All fit operations use observed training cells only.
    """
    B = np.zeros((a.C.shape[1], a.X.shape[1]))
    for j in range(a.X.shape[1]):
        good = np.isfinite(a.X[:, j]); yy = a.y[good]
        x = a.X[good, j].copy(); c = a.C[good].copy()
        for k in (0, 1):
            rows = yy == k
            x[rows] -= x[rows].mean()
            c[rows] -= c[rows].mean(axis=0)
        if c.shape[1]:
            B[:, j] = np.linalg.solve(c.T @ c + np.eye(c.shape[1]), c.T @ x)
    r = a.X - a.C @ B; rt = b.X - b.C @ B
    center = np.nanmean(r, axis=0); scale = np.nanstd(r, axis=0)
    scale = np.where(scale > 1e-10, scale, 1.)
    return (r-center)/scale, (rt-center)/scale


def dc_pair_correlations(r, y, ij):
    """Pairwise observed Pearson correlations; no imputation for network estimation."""
    out = np.zeros((2, len(ij))); counts = np.zeros((2, len(ij)), int)
    valid = np.ones(len(ij), bool)
    for k in (0, 1):
        z = r[y==k]
        for e, (j,l) in enumerate(ij):
            m = np.isfinite(z[:,j]) & np.isfinite(z[:,l]); counts[k,e] = m.sum()
            if m.sum() < DC_MIN_PAIR:
                valid[e] = False; continue
            x = z[m,j]; v = z[m,l]; x = x-x.mean(); v = v-v.mean()
            den = np.linalg.norm(x)*np.linalg.norm(v)
            if den < 1e-10:
                valid[e] = False; continue
            out[k,e] = np.clip(x@v/den,-1.,1.)
    return out, counts, valid


def dc_products(r, rt, ij):
    """Standardized observed products. Missing product = its training observed mean
    (zero on standardized scale), not a class-specific estimate.
    """
    ii,jj=ij.T; z=r[:,ii]*r[:,jj]; zt=rt[:,ii]*rt[:,jj]
    mu=np.nanmean(z,axis=0); sd=np.nanstd(z,axis=0)
    valid=np.isfinite(mu)&np.isfinite(sd)&(sd>1e-10)
    mu=np.where(valid,mu,0.); sd=np.where(valid,sd,1.)
    return np.where(np.isfinite(z),(z-mu)/sd,0.), np.where(np.isfinite(zt),(zt-mu)/sd,0.), valid


def dc_prepare(train, test):
    from itertools import combinations
    prep=FoldPreprocessor(.30).fit(train); a,b=prep.transform(train),prep.transform(test)
    raw=np.column_stack([a.X_median,a.C]); rawt=np.column_stack([b.X_median,b.C])
    r,rt=dc_residuals(a,b)
    ij=np.array(list(combinations(range(r.shape[1]),2)),dtype=int).reshape(-1,2)
    if not len(ij): raise ValueError('At least two laboratory indicators required')
    corr,counts,valid=dc_pair_correlations(r,a.y,ij)
    z,zt,pvalid=dc_products(r,rt,ij); valid &= pvalid
    d=corr[1]-corr[0]; d=np.where(valid,d,0.)
    # Signed difference; rank by magnitude, not by a significance claim.
    net=np.abs(d)
    # Non-network matching: same residual products, rank by incremental
    # association with residuals from a fixed ridge main-effect classifier.
    main=LogisticRegression(C=1.,max_iter=2000,tol=1e-8).fit(raw,a.y)
    u=z.T@(a.y-main.predict_proba(raw)[:,1])/len(a.y); u=np.where(valid,u,0.)
    ids=np.flatnonzero(valid)
    if not len(ids): raise ValueError('No eligible paired correlations')
    nr=ids[np.argsort(-net[ids],kind='stable')]
    ur=ids[np.argsort(-np.abs(u[ids]),kind='stable')]
    from data import GROUPS
    blocks=[]; s=[]; st=[]; us=[]; ust=[]
    for g,h in combinations(GROUPS,2):
        e=np.array([i for i,(j,l) in enumerate(ij) if valid[i] and {a.feature_groups[j],a.feature_groups[l]}=={g,h}],int)
        def project(w):
            v=w[e]; den=np.abs(v).sum()
            if den<=1e-12: return np.zeros(len(a.y)),np.zeros(len(b.y))
            return z[:,e]@v/den,zt[:,e]@v/den
        x,xt=project(d); ux,uxt=project(u)
        s.append(x); st.append(xt); us.append(ux); ust.append(uxt)
        blocks.append(dict(systems=[g,h],eligible_edges=int(len(e)),
            mean_squared_correlation_difference=float(np.mean(d[e]**2)) if len(e) else None))
    return dict(raw=raw,rawt=rawt,z=z,zt=zt,net_order=nr,unguided_order=ur,
                system=np.column_stack(s),systemt=np.column_stack(st),
                usystem=np.column_stack(us),usystemt=np.column_stack(ust),
                ij=ij,corr=corr,counts=counts,d=d,u=u,valid=valid,blocks=blocks,
                names=a.feature_names,groups=a.feature_groups,dropped=prep.dropped,
                y=a.y,yt=b.y)


def dc_design(pack,variant,K=None):
    a,b=pack['raw'],pack['rawt']; za,zb=[],[]
    selected=np.empty(0,int)
    if variant in ('Differential Edges','Edges + System Network','Matched Unguided Edges'):
        order=pack['unguided_order'] if variant=='Matched Unguided Edges' else pack['net_order']
        selected=order[:K]; za.append(pack['z'][:,selected]); zb.append(pack['zt'][:,selected])
    if variant in ('System Network','Edges + System Network'):
        za.append(pack['system']); zb.append(pack['systemt'])
    if variant=='Matched Unguided System':
        za.append(pack['usystem']); zb.append(pack['usystemt'])
    return np.column_stack([a]+za),np.column_stack([b]+zb),selected


def dc_predict(pack,family,variant,K,n_components,seed,xgb_class):
    a,b,selected=dc_design(pack,variant,K); y=pack['y']
    if family=='XGBoost':
        est=xgb_class(**parameters(seed)['XGBoost']).fit(a,y)
        pred=est.predict_proba(b)[:,1]
    else:
        # PLS-DA variant: supervised PLS scores followed by ridge logistic
        # discrimination. Scaling and both fits are training-only.
        from sklearn.cross_decomposition import PLSRegression
        from sklearn.preprocessing import StandardScaler
        scaler=StandardScaler().fit(a); x=scaler.transform(a); xt=scaler.transform(b)
        ncomp=min(n_components,int(np.linalg.matrix_rank(x)),len(y)-1)
        if ncomp<1: raise ValueError('PLS design has zero rank')
        pls=PLSRegression(n_components=ncomp,scale=False,max_iter=500,tol=1e-8).fit(x,y.astype(float))
        t,tt=pls.transform(x),pls.transform(xt)
        ts=StandardScaler().fit(t)
        clf=LogisticRegression(C=1.,max_iter=2000,tol=1e-8).fit(ts.transform(t),y)
        pred=clf.predict_proba(ts.transform(tt))[:,1]
    return np.asarray(pred,float),selected


def dc_configs(family,variant):
    ks=DC_K if variant in ('Differential Edges','Edges + System Network','Matched Unguided Edges') else (None,)
    comps=DC_COMPONENTS if family=='PLS-DA' else (None,)
    return [(k,c) for k in ks for c in comps]


def dc_evaluate(cohort,seed,report,xgb_class):
    y=cohort.y; n=len(y); folds=np.full(n,-1,int)
    oof={name:np.full(n,np.nan) for name in DC_NAMES}
    for f,(tr,te) in enumerate(stratified_splits(y,N_FOLDS,seed),1):
        start=time.perf_counter(); train,test=cohort.subset(tr),cohort.subset(te)
        inner=[dc_prepare(train.subset(it),train.subset(iv)) for it,iv in stratified_splits(train.y,DC_INNER,seed+f)]
        full=dc_prepare(train,test); selections={}; fm={}; search={}
        for family in DC_FAMILIES:
            for variant in DC_VARIANTS:
                name=f'{family} | {variant}'; configs=dc_configs(family,variant); trials=[]
                # Fixed-config XGBoost variants do not require inner fitting.
                if len(configs)>1:
                    for k,c in configs:
                        aucs=[float(roc_auc_score(p['yt'],dc_predict(p,family,variant,k,c,seed,xgb_class)[0])) for p in inner]
                        trials.append(dict(K=k,n_components=c,mean_AUROC=float(np.mean(aucs)),fold_AUROC=aucs))
                    # Stable order breaks exact ties toward smaller K/components.
                    best=max(range(len(trials)),key=lambda i:trials[i]['mean_AUROC'])
                    k,c=configs[best]
                else: k,c=configs[0]
                p,sel=dc_predict(full,family,variant,k,c,seed,xgb_class)
                fm[name]=metrics(test.y,p); oof[name][te]=p
                selections[name]=dict(K=k,n_components=c,selected_edges=[[full['names'][j],full['names'][l]] for j,l in full['ij'][sel]])
                search[name]=trials
        if np.any(folds[te]!=-1): raise RuntimeError('Outer fold overlap')
        folds[te]=f
        edges=[]
        for i in full['net_order'][:20]:
            j,l=full['ij'][i]
            edges.append(dict(edge=[full['names'][j],full['names'][l]],groups=[full['groups'][j],full['groups'][l]],
                         rho_nonsevere=float(full['corr'][0,i]),rho_severe=float(full['corr'][1,i]),
                         difference=float(full['d'][i]),pair_counts=full['counts'][:,i].tolist()))
        report['folds'].append(dict(fold=f,train_n=len(tr),test_n=len(te),dropped=full['dropped'],
             metrics=fm,selected=selections,inner_search=search,top_training_differential_edges=edges,
             training_system_differences=full['blocks'],eligible_edges=int(full['valid'].sum()),elapsed_seconds=time.perf_counter()-start))
        print(f'Fold {f}/{N_FOLDS} | '+' | '.join(f'{name}: {fm[name]["AUROC"]:.3f}' for name in DC_NAMES if 'Matched' not in name),flush=True)
    if np.any(folds<1) or any(not np.isfinite(p).all() for p in oof.values()): raise RuntimeError('Incomplete OOF')
    report['pooled_oof_metrics']={name:metrics(y,p) for name,p in oof.items()}
    report['fold_mean_sd']={name:{key:dict(mean=float(np.mean([f['metrics'][name][key] for f in report['folds']])),sd=float(np.std([f['metrics'][name][key] for f in report['folds']],ddof=1))) for key in report['pooled_oof_metrics'][name] if key not in ('TN','FP','FN','TP')} for name in DC_NAMES}
    order=np.random.default_rng(seed+1000).permutation(n)
    report['oof']=dict(order='shuffled aligned rows, not source workbook order',y=y[order].tolist(),fold=folds[order].tolist(),probabilities={k:v[order].tolist() for k,v in oof.items()})
    report['incremental_AUROC']={name:report['pooled_oof_metrics'][name]['AUROC']-report['pooled_oof_metrics'][name.split(' | ')[0]+' | Raw']['AUROC'] for name in DC_NAMES if not name.endswith(' | Raw')}
    report['network_minus_matched_AUROC']={family:{v:report['pooled_oof_metrics'][f'{family} | {v}']['AUROC']-report['pooled_oof_metrics'][f'{family} | {m}']['AUROC'] for v,m in [('Differential Edges','Matched Unguided Edges'),('System Network','Matched Unguided System')]} for family in DC_FAMILIES}
    # Descriptive consistency; overlapping training folds are not independent.
    from collections import Counter
    counts=Counter(tuple(e['edge']) for f in report['folds'] for e in f['top_training_differential_edges'])
    report['top20_edge_fold_frequency']=[dict(edge=list(e),folds=int(c)) for e,c in counts.most_common()]
    return report


def dc_attach_reference(report,path):
    if path is None:
        report['baseline_reference_status']='no historical reference found; new matched results still valid'; return
    ref=json.loads(Path(path).read_text(encoding='utf-8'))
    if ref.get('status')!='PASS_TABPFN_COMPARISON': raise ValueError('Use experiment_tabpfn_summary.json as reference')
    if ref['seed']!=report['seed'] or ref['n_folds']!=N_FOLDS or ref['oof']['y']!=report['oof']['y'] or ref['oof']['fold']!=report['oof']['fold']:
        raise ValueError('Historical label or fold mismatch')
    for k in ('unchanged_baseline_metrics','unchanged_baseline_fold_mean_sd','previous_network_metrics','previous_fusion_metrics','previous_tuned_metrics'):
        if k in ref: report[k]=ref[k]
    report['previous_tabpfn_metrics']=ref['pooled_oof_metrics']
    report['baseline_reference_status']='historical metrics unchanged; aligned labels and folds, no workbook identity hash; XGBoost | Raw is a new matched comparator using historical settings'
    report['historical_vs_matched_xgb_AUROC_difference']=report['pooled_oof_metrics']['XGBoost | Raw']['AUROC']-ref['unchanged_baseline_metrics']['XGBoost']['AUROC']


def dc_main():
    p=argparse.ArgumentParser(description='Differential Pearson correlation biomarkers + PLS-DA / XGBoost feasibility')
    p.add_argument('--file',type=Path); p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_correlation_summary.json'))
    p.add_argument('--reference',type=Path,default=None); p.add_argument('--seed',type=int,default=SEED)
    args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient before cross-validation')
    ref=args.reference
    if ref is None and Path('experiment_tabpfn_summary.json').is_file(): ref=Path('experiment_tabpfn_summary.json')
    report=dict(experiment='Clinical feasibility: differential correlation biomarkers',seed=args.seed,n_folds=N_FOLDS,threshold=THRESHOLD,folds=[],
        settings=dict(inner_folds=DC_INNER,edge_K=DC_K,PLS_components=DC_COMPONENTS,min_observed_pairs_per_class=DC_MIN_PAIR,
                      context_ridge=1.,PLS_logistic_C=1.,XGBoost=parameters(args.seed)['XGBoost']),
        notes=['Primary Pearson correlation on M0-transformed, context-adjusted labs; class-specific intercepts used only when fitting common slopes in training; prediction transformation never uses patient stage.',
               'Pairwise observed correlations, rank by absolute difference; no edge significance claim. Products standardized on observed training products, missing products set to training mean. System features are signed correlation-difference weighted averages across 15 cross-system blocks.',
               'Matched unguided features use training-only residual association scores, with identical candidate K grid and analogous system aggregation. K may differ by independently selected model.',
               'PLS-DA implemented as supervised PLSRegression projection plus ridge logistic classifier; no external probability calibration. Component count and edge K selected by inner mean AUROC; XGBoost settings fixed as historical. A new matched raw XGBoost is run for same-environment comparison; historical baseline results never overwritten.',
               'All network discovery and supervised feature selection repeated inside each inner and outer training fold. Descriptive training-fold edge frequency is not formal statistical inference.',
               'Repeated cohort inspection: exploratory only; laboratory timing not verified. No clinical utility or significance claim.'])
    try:
        import xgboost
        report['versions']=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__)
        cohort=load_cohort(args.file,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False))
        with threadpool_limits(limits=1): dc_evaluate(cohort,args.seed,report,xgboost.XGBClassifier)
        try: dc_attach_reference(report,ref)
        except (ValueError,KeyError,TypeError,OSError) as exc: report['baseline_reference_status']=f'not imported: {exc}'
        report['status']='PASS_DIFFERENTIAL_CORRELATION_COMPARISON'
    except Exception as exc:
        report['status']='FAIL_DIFFERENTIAL_CORRELATION_COMPARISON'; report['blocker']=f'{type(exc).__name__}: {exc}'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status']!='PASS_DIFFERENTIAL_CORRELATION_COMPARISON': raise SystemExit(2)
    for name,m in report['pooled_oof_metrics'].items(): print(name,' | '.join(f'{k}={m[k]:.4f}' for k in ('AUROC','AUPRC','Balanced_Accuracy','Sensitivity','Brier')),flush=True)


# --- Cross-classifier clinical validation of differential network biomarkers ---
MC_FAMILIES = ('Logistic Regression', 'Elastic Net Logistic Regression', 'PLS-DA',
               'Random Forest', 'XGBoost', 'TabPFN')
MC_VARIANTS = ('Raw', 'Differential', 'Discriminative', 'Joint')
MC_NAMES = tuple(f'{f} | {v}' for f in MC_FAMILIES for v in MC_VARIANTS)
MC_ANCHORS = ('Logistic Regression', 'PLS-DA', 'XGBoost')
MC_ALPHAS = (.1, .25, .5)


def mc_prepare(train, test):
    """Reuse the previously validated differential-correlation representation.
    TabPFN retains its earlier native categorical/NaN input convention. All
    classifiers share exactly the same candidate products and edge rankings.
    """
    from scipy.stats import rankdata
    pack=dc_prepare(train,test)
    ids=np.flatnonzero(pack['valid'])
    q=np.abs(pack['d'][ids]); u=np.abs(pack['u'][ids])
    def percentile(v):
        return (rankdata(v,method='average')-.5)/len(v)
    qr,ur=percentile(q),percentile(u)
    pack['q_rank']=np.zeros(len(pack['ij'])); pack['u_rank']=np.zeros(len(pack['ij']))
    pack['q_rank'][ids]=qr; pack['u_rank'][ids]=ur
    pack['joint_orders']={alpha:ids[np.argsort(-((1-alpha)*ur+alpha*qr),kind='stable')] for alpha in MC_ALPHAS}
    labs=list(pack['names']); ctx=('sex','underlying_disease','drug_type')
    mappings={k:{v:j for j,v in enumerate(sorted(str(v) for v in train.C[k].dropna().unique()))} for k in ctx}
    def native(c):
        cols=[c.X[k].to_numpy(float) for k in labs]+[c.C['age'].to_numpy(float)]
        cols += [c.C[k].map(mappings[k]).to_numpy(float) for k in ctx]
        return np.column_stack(cols)
    pack['tp_raw']=native(train); pack['tp_rawt']=native(test)
    pack['tp_cat']=list(range(len(labs)+1,len(labs)+4))
    return pack


def mc_design(pack, family, variant, K=None, alpha=None):
    a,b=(pack['tp_raw'],pack['tp_rawt']) if family=='TabPFN' else (pack['raw'],pack['rawt'])
    if variant=='Raw': return a,b,np.empty(0,int)
    if variant=='Differential': order=pack['net_order']
    elif variant=='Discriminative': order=pack['unguided_order']
    elif variant=='Joint': order=pack['joint_orders'][alpha]
    else: raise ValueError(f'Unknown variant: {variant}')
    if K is None or K<1: raise ValueError('Positive K required')
    ids=order[:K]
    return np.column_stack([a,pack['z'][:,ids]]),np.column_stack([b,pack['zt'][:,ids]]),ids


def mc_predict(pack,family,variant,K,alpha,n_components,seed,xgb_class,tp_factory):
    from sklearn.preprocessing import StandardScaler
    from sklearn.cross_decomposition import PLSRegression
    a,b,ids=mc_design(pack,family,variant,K,alpha); y=pack['y']
    if family=='TabPFN':
        if tp_factory is None: raise ValueError('TabPFN classifier factory required')
        clf=tp_factory(pack['tp_cat'],seed)
        clf.fit(a,y); p=np.asarray(clf.predict_proba(b),float)
    elif family=='PLS-DA':
        sc=StandardScaler().fit(a); x,xt=sc.transform(a),sc.transform(b)
        nc=min(int(n_components),int(np.linalg.matrix_rank(x)),len(y)-1)
        if nc<1: raise ValueError('Zero-rank PLS design')
        pls=PLSRegression(n_components=nc,scale=False,max_iter=500,tol=1e-8).fit(x,y.astype(float))
        t,tt=pls.transform(x),pls.transform(xt)
        ts=StandardScaler().fit(t)
        clf=LogisticRegression(C=1.,max_iter=2000,tol=1e-8).fit(ts.transform(t),y)
        p=clf.predict_proba(ts.transform(tt))
    else:
        pars=parameters(seed)[family]
        if family=='XGBoost': clf=xgb_class(**pars)
        elif family=='Random Forest': clf=RandomForestClassifier(**pars)
        else: clf=LogisticRegression(**pars)
        clf.fit(a,y)
        if family in MC_FAMILIES[:2] and np.max(clf.n_iter_)>=clf.max_iter:
            raise RuntimeError(f'{family} did not converge')
        p=clf.predict_proba(b)
    classes=np.asarray(clf.classes_)
    if p.shape!=(len(b),2) or set(classes)!={0,1} or not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-5):
        raise ValueError(f'{family}: invalid probability array')
    pred=np.asarray(p[:,int(np.flatnonzero(classes==1)[0])],float)
    if np.any((pred<0)|(pred>1)): raise ValueError('Probability outside [0,1]')
    return pred,ids


def mc_select(inner,seed,xgb_class):
    """Common K for all augmented branches and all classifiers.
    Select K on mean inner AUC across three anchor classifiers and both single-
    score branches; then select a strictly positive alpha at that K. PLS
    components are selected separately for each branch. No outer test data.
    """
    cache={}
    def score(f,v,k,a,c):
        key=(f,v,k,a,c)
        if key not in cache:
            cache[key]=[float(roc_auc_score(p['yt'],mc_predict(p,f,v,k,a,c,seed,xgb_class,None)[0])) for p in inner]
        return cache[key]
    def anchors(v,k,a):
        return {f:score(f,v,k,a,2 if f=='PLS-DA' else None) for f in MC_ANCHORS}
    def average(vals): return float(np.mean([x for l in vals.values() for x in l]))
    max_k=min(int(p['valid'].sum()) for p in inner)
    ks=[k for k in DC_K if k<=max_k]
    if not ks: ks=[max_k]
    kr=[]
    for k in ks:
        d=anchors('Differential',k,None); u=anchors('Discriminative',k,None)
        kr.append(dict(K=k,Differential=d,Discriminative=u,mean_AUROC=(average(d)+average(u))/2))
    K=max(kr,key=lambda r:r['mean_AUROC'])['K']
    ar=[]
    for alpha in MC_ALPHAS:
        a=anchors('Joint',K,alpha)
        ar.append(dict(alpha=alpha,anchor_fold_AUROC=a,mean_AUROC=average(a)))
    alpha=max(ar,key=lambda r:r['mean_AUROC'])['alpha']
    pls_search={}; components={}
    for v in MC_VARIANTS:
        k=None if v=='Raw' else K; a=alpha if v=='Joint' else None
        rows=[dict(n_components=c,fold_AUROC=score('PLS-DA',v,k,a,c)) for c in DC_COMPONENTS]
        for row in rows: row['mean_AUROC']=float(np.mean(row['fold_AUROC']))
        components[v]=max(rows,key=lambda r:r['mean_AUROC'])['n_components']; pls_search[v]=rows
    return K,alpha,components,dict(K_search=kr,alpha_search=ar,PLS_search=pls_search)


def mc_evaluate(cohort,seed,report,xgb_class,tp_factory):
    from collections import Counter
    y=cohort.y; n=len(y); folds=np.full(n,-1,int)
    oof={name:np.full(n,np.nan) for name in MC_NAMES}
    for f,(tr,te) in enumerate(stratified_splits(y,N_FOLDS,seed),1):
        start=time.perf_counter(); train,test=cohort.subset(tr),cohort.subset(te)
        if np.intersect1d(tr,te).size or np.any(folds[te]!=-1): raise RuntimeError('Outer overlap')
        inner=[mc_prepare(train.subset(it),train.subset(iv)) for it,iv in stratified_splits(train.y,DC_INNER,seed+f)]
        K,alpha,comps,search=mc_select(inner,seed,xgb_class)
        full=mc_prepare(train,test)
        if int(full['valid'].sum())<K: raise ValueError('Outer training has fewer eligible edges than selected K')
        fm={}; edges={}; timing={}
        for v in MC_VARIANTS:
            k=None if v=='Raw' else K; a=alpha if v=='Joint' else None
            _,_,ids=mc_design(full,'Logistic Regression',v,k,a)
            edges[v]=[dict(edge=[full['names'][j],full['names'][l]],rho_nonsevere=float(full['corr'][0,e]),
                           rho_severe=float(full['corr'][1,e]),difference=float(full['d'][e]),
                           discriminative_score=float(full['u'][e]),network_percentile=float(full['q_rank'][e]),
                           discriminative_percentile=float(full['u_rank'][e]),pair_counts=full['counts'][:,e].tolist())
                      for e in ids for j,l in [full['ij'][e]]]
            for family in MC_FAMILIES:
                name=f'{family} | {v}'; t=time.perf_counter()
                p,actual=mc_predict(full,family,v,k,a,comps[v] if family=='PLS-DA' else None,seed,xgb_class,tp_factory)
                if not np.array_equal(actual,ids): raise RuntimeError('Unmatched features across classifiers')
                fm[name]=metrics(test.y,p); oof[name][te]=p; timing[name]=round(time.perf_counter()-t,3)
        folds[te]=f
        report['folds'].append(dict(fold=f,train_n=len(tr),test_n=len(te),dropped=full['dropped'],eligible_edges=int(full['valid'].sum()),
             selected=dict(K=K,alpha=alpha,PLS_components=comps),selected_edges=edges,inner_search=search,metrics=fm,
             training_system_differences=full['blocks'],elapsed_seconds=time.perf_counter()-start,model_seconds=timing))
        print(f'Fold {f}/{N_FOLDS} | K={K}, alpha={alpha} | '+' | '.join(f'{family}: '+ '/'.join(f'{fm[family+" | "+v]["AUROC"]:.3f}' for v in MC_VARIANTS) for family in MC_FAMILIES),flush=True)
    if np.any(folds<1) or any(not np.isfinite(p).all() for p in oof.values()): raise RuntimeError('Incomplete OOF')
    pooled={name:metrics(y,p) for name,p in oof.items()}; report['pooled_oof_metrics']=pooled
    report['fold_mean_sd']={name:{key:dict(mean=float(np.mean([f['metrics'][name][key] for f in report['folds']])),sd=float(np.std([f['metrics'][name][key] for f in report['folds']],ddof=1))) for key in pooled[name] if key not in ('TN','FP','FN','TP')} for name in MC_NAMES}
    order=np.random.default_rng(seed+1000).permutation(n)
    report['oof']=dict(order='shuffled aligned rows, not source workbook order',y=y[order].tolist(),fold=folds[order].tolist(),probabilities={k:v[order].tolist() for k,v in oof.items()})
    # Positive change means improvement for all metrics below, including Brier.
    comparisons=[('Differential','Raw'),('Discriminative','Raw'),('Joint','Raw'),('Joint','Discriminative')]
    keys=('AUROC','AUPRC','Balanced_Accuracy','Sensitivity','Specificity','Brier')
    report['paired_increment']={}
    report['cross_classifier_summary']={}
    for v,w in comparisons:
        label=f'{v} minus {w}'
        diffs={family:{key:(pooled[family+' | '+v][key]-pooled[family+' | '+w][key])*(-1 if key=='Brier' else 1) for key in keys} for family in MC_FAMILIES}
        report['paired_increment'][label]=diffs
        report['cross_classifier_summary'][label]={key:dict(mean=float(np.mean([d[key] for d in diffs.values()])),n_improved=sum(d[key]>1e-12 for d in diffs.values())) for key in keys}
    report['edge_fold_frequency']={v:[dict(edge=list(e),folds=int(c)) for e,c in Counter(tuple(e['edge']) for f in report['folds'] for e in f['selected_edges'][v]).most_common()] for v in MC_VARIANTS[1:]}
    return report


def mc_attach_reference(report,path):
    if path is None:
        report['baseline_reference_status']='no historical reference supplied; new matched results valid'; return
    ref=json.loads(Path(path).read_text(encoding='utf-8'))
    if ref.get('status')!='PASS_DIFFERENTIAL_CORRELATION_COMPARISON': raise ValueError('Use experiment_correlation_summary.json as reference')
    if ref['seed']!=report['seed'] or ref['n_folds']!=N_FOLDS or ref['oof']['y']!=report['oof']['y'] or ref['oof']['fold']!=report['oof']['fold']:
        raise ValueError('Historical seed, labels or fold assignments mismatch')
    for k in ('unchanged_baseline_metrics','unchanged_baseline_fold_mean_sd','previous_network_metrics','previous_fusion_metrics','previous_tuned_metrics','previous_tabpfn_metrics'):
        if k in ref: report[k]=ref[k]
    report['previous_correlation_metrics']=ref['pooled_oof_metrics']
    report['baseline_reference_status']='historical metrics copied without alteration; labels/folds aligned; workbook identity not cryptographically verified'
    report['previous_vs_current_raw_XGB_max_probability_difference']=float(np.max(np.abs(np.array(ref['oof']['probabilities']['XGBoost | Raw'])-np.array(report['oof']['probabilities']['XGBoost | Raw']))))


def mc_main():
    import importlib.metadata as md
    p=argparse.ArgumentParser(description='Six classifiers x four matched feature sets: clinical differential network validation')
    p.add_argument('--file',type=Path); p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_multiclassifier_summary.json'))
    p.add_argument('--reference',type=Path,default=None); p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu'); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--n-estimators',type=int,default=4); p.add_argument('--model-path',type=Path,default=None)
    args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient before cross-validation')
    if args.threads<1 or args.n_estimators<1: p.error('Positive threads and estimators required')
    if args.model_path is not None and not args.model_path.is_file(): p.error('Checkpoint path does not exist')
    ref=args.reference or (Path('experiment_correlation_summary.json') if Path('experiment_correlation_summary.json').is_file() else None)
    if ref is not None and ref.resolve()==args.output.resolve(): p.error('Output must not overwrite reference')
    protected=('experiment_summary.json','experiment_summary(1).json','experiment_tuned_summary.json','experiment_fusion_summary.json','experiment_network_summary.json','experiment_tabpfn_summary.json','experiment_correlation_summary.json')
    if args.output.name in protected: p.error('Output must not overwrite a historical experiment')
    report=dict(experiment='Cross-classifier clinical validation of differential correlation biomarkers',seed=args.seed,n_folds=N_FOLDS,threshold=THRESHOLD,folds=[],
        settings=dict(families=MC_FAMILIES,variants=MC_VARIANTS,inner_folds=DC_INNER,edge_K=DC_K,joint_alpha=MC_ALPHAS,anchor_classifiers=MC_ANCHORS,anchor_PLS_components=2,
                      PLS_components=DC_COMPONENTS,min_observed_pairs_per_class=DC_MIN_PAIR,context_ridge=1.,PLS_logistic_C=1.,
                      classifier_settings={k:parameters(args.seed)[k] for k in MC_FAMILIES if k not in ('PLS-DA','TabPFN')},
                      tabpfn=dict(required_package_version=TP_VERSION,device=args.device,n_estimators=args.n_estimators,threads=args.threads,model_path=args.model_path.name if args.model_path else 'official v2 default')),
        notes=['All feature discovery is training-only, repeated in inner and outer folds. Pearson on context-adjusted transformed labs, pairwise observed data; no edge significance claim. Discriminative score is signed mean standardized product times residual from ridge main-effect classifier; rank by absolute value.',
               'Joint ranking uses (1-alpha)*percentile(abs(discriminative score)) + alpha*percentile(abs(Pearson difference)); ties use average ranks. Alpha strictly positive; alpha=0 corresponds to Discriminative. All augmented branches and all classifiers use a common K selected by average inner AUROC over LR, PLS-DA (2 components), XGBoost and Differential/Discriminative variants; then select alpha on anchor mean Joint AUROC at that K. This deliberately changes prior model-specific K selection; previous XGB 0.67 not guaranteed.',
               'PLS components selected per variant on the same inner folds; PLS-DA implemented as PLS projection plus ridge logistic. Other classifier hyperparameters fixed to historical settings. TabPFN never used for inner tuning; only 20 final fold fits, no model fine-tuning.',
               'All classifiers receive the same selected interaction features. Conventional classifiers use median-imputed standardized labs and encoded context from M0; TabPFN uses M0 log-transformed labs with native NaN and training-only nominal categories as in its prior experiment. Missing interaction products mapped to training mean (0 standardized).',
               'New matched raw controls rerun; historical baseline metrics are preserved separately. Cross-classifier means and counts are descriptive (same patients, not independent replications); Brier increment reported as error reduction. No formal network inference, confidence intervals, or threshold tuning in this screening.',
               'Repeatedly inspected single surgical cohort; exploratory internal validation only. Lab measurement timing unverified. No prospective or causal claim. TabPFN inference local; initial official checkpoint retrieval may require internet.'])
    try:
        import xgboost
        version=md.version('tabpfn')
        if version!=TP_VERSION: raise RuntimeError(f'Expected tabpfn=={TP_VERSION}; found {version}')
        import torch
        from tabpfn import TabPFNClassifier
        torch.set_num_threads(args.threads)
        if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        report['versions']=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,tabpfn=version,torch=str(torch.__version__))
        def factory(cat,seed):
            kw=dict(device=args.device,n_estimators=args.n_estimators,random_state=seed,categorical_features_indices=cat)
            if args.model_path is not None: kw['model_path']=args.model_path
            return TabPFNClassifier(**kw)
        cohort=load_cohort(args.file,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False))
        with threadpool_limits(limits=args.threads): mc_evaluate(cohort,args.seed,report,xgboost.XGBClassifier,factory)
        try: mc_attach_reference(report,ref)
        except (ValueError,KeyError,TypeError,OSError) as exc: report['baseline_reference_status']=f'not imported: {exc}'
        report['status']='PASS_MULTICLASSIFIER_NETWORK_COMPARISON'
    except Exception as exc:
        report['status']='FAIL_MULTICLASSIFIER_NETWORK_COMPARISON'; report['blocker']=f'{type(exc).__name__}: {exc}'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status']!='PASS_MULTICLASSIFIER_NETWORK_COMPARISON': raise SystemExit(2)
    for name,m in report['pooled_oof_metrics'].items(): print(name,' | '.join(f'{k}={m[k]:.4f}' for k in ('AUROC','AUPRC','Balanced_Accuracy','Sensitivity','Brier')),flush=True)


# --- Differential correlation inference ---
DI_VARIANTS = ('Pearson', 'Spearman', 'Winsorized Pearson', 'Stage II vs III', 'Complete cases')


def di_adjust(x,c,y,winsor=False):
    # Same common ridge slopes as dc_residuals, refitted on each resample.
    if winsor:
        lo,hi=np.nanquantile(x,[.01,.99],axis=0); x=np.clip(x,lo,hi)
    r=x.copy()
    for j in range(x.shape[1]):
        m=np.isfinite(x[:,j]); v=x[m,j].copy(); z=c[m].copy(); yy=y[m]
        for k in (0,1):
            t=yy==k
            if t.any(): v[t]-=v[t].mean(); z[t]-=z[t].mean(axis=0)
        if c.shape[1]: r[:,j]-=c@np.linalg.solve(z.T@z+np.eye(c.shape[1]),z.T@v)
    return r


def di_correlations(r,y,ij,spearman=False):
    from scipy.stats import rankdata
    ii,jj=ij.T; out=[]; counts=[]
    for k in (0,1):
        z=r[y==k]; m=np.isfinite(z).astype(float); v=np.nan_to_num(z,nan=0.)
        n=(m.T@m)[ii,jj]; counts.append(n.astype(int))
        if spearman:
            a=z[:,ii].copy(); b=z[:,jj].copy(); good=np.isfinite(a)&np.isfinite(b)
            a[~good]=np.nan; b[~good]=np.nan
            a=rankdata(a,axis=0,nan_policy='omit'); b=rankdata(b,axis=0,nan_policy='omit')
            a=np.where(good,a-(n+1)/2,0.); b=np.where(good,b-(n+1)/2,0.)
            cross=(a*b).sum(axis=0); va=(a*a).sum(axis=0); vb=(b*b).sum(axis=0)
        else:
            s=v.T@m; ss=(v*v).T@m; cross=(v.T@v)[ii,jj]
            sa=s[ii,jj]; sb=s[jj,ii]; nn=np.maximum(n,1)
            cross=cross-sa*sb/nn; va=ss[ii,jj]-sa*sa/nn; vb=ss[jj,ii]-sb*sb/nn
        den=np.sqrt(np.maximum(va,0)*np.maximum(vb,0))
        rho=np.full(len(ij),np.nan); valid=(n>=DC_MIN_PAIR)&(den>1e-10)
        rho[valid]=np.clip(cross[valid]/den[valid],-1.,1.); out.append(rho)
    return np.array(out),np.array(counts)


def di_adjust_p(p,method):
    p=np.asarray(p,float); n=len(p); order=np.argsort(p); z=p[order]; rank=np.arange(1,n+1)
    if method=='holm': a=np.maximum.accumulate(z*(n-rank+1))
    elif method=='bh': a=np.minimum.accumulate((z*n/rank)[::-1])[::-1]
    else: raise ValueError(method)
    out=np.empty(n); out[order]=np.minimum(1.,a); return out


def di_empirical(null,observed):
    return (1+np.count_nonzero(null>=observed,axis=0))/(len(null)+1)


def di_analyze(cohort,variant,B,seed):
    from itertools import combinations
    from data import GROUPS
    start=time.perf_counter()
    if variant=='Stage II vs III': cohort=cohort.subset(np.flatnonzero(cohort.stage!=1))
    if variant=='Complete cases': cohort=cohort.subset(np.flatnonzero(cohort.X.notna().all(axis=1).to_numpy()))
    a=FoldPreprocessor(.30).fit(cohort).transform(cohort); x,c,y=a.X,a.C,a.y
    ij=np.array(list(combinations(range(x.shape[1]),2)),int)
    if not len(ij): raise ValueError('No candidate pairs')
    def calc(xx,cc,yy):
        return di_correlations(di_adjust(xx,cc,yy,variant=='Winsorized Pearson'),yy,ij,variant=='Spearman')
    rho,counts=calc(x,c,y); valid=np.isfinite(rho).all(axis=0)
    if not valid.any(): raise ValueError('No eligible correlation pairs')
    d=rho[1,valid]-rho[0,valid]; pairs=ij[valid]
    rng=np.random.default_rng(seed); groups=[np.flatnonzero(y==k) for k in (0,1)]
    boot=np.empty((B,len(d))); accepted=attempts=0
    # Fixed edge family; do not silently change tested edges in resamples.
    while accepted<B and attempts<B+max(100,B//5):
        attempts+=1; idx=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        br,_=calc(x[idx],c[idx],y[idx]); delta=br[1,valid]-br[0,valid]
        if not np.isfinite(delta).all(): continue
        boot[accepted]=delta; accepted+=1
    if accepted!=B or (attempts-accepted)/attempts>.05:
        raise RuntimeError(f'Excess invalid bootstrap draws: {accepted}/{attempts}')
    err=boot-d; se=boot.std(axis=0,ddof=1)
    if np.any(se<1e-10): raise RuntimeError('Degenerate bootstrap standard error')
    obs=d/se; null=err/se; mx=np.max(np.abs(null),axis=1)
    crit=float(np.quantile(mx,.95,method='higher'))
    ep=di_empirical(np.abs(null),np.abs(obs)); adj=di_empirical(mx[:,None],np.abs(obs))
    bh=di_adjust_p(ep,'bh'); holm=di_adjust_p(ep,'holm'); lo,hi=np.quantile(err,[.025,.975],axis=0)
    edges=[]
    for e,(j,l) in enumerate(pairs):
        orig=np.flatnonzero(valid)[e]
        edges.append(dict(edge=[a.feature_names[j],a.feature_names[l]],systems=[a.feature_groups[j],a.feature_groups[l]],
          rho_nonsevere=float(rho[0,orig]),rho_severe=float(rho[1,orig]),difference=float(d[e]),pair_counts=counts[:,orig].tolist(),
          bootstrap_se=float(se[e]),bootstrap_same_sign_fraction=float(np.mean(np.sign(boot[:,e])==np.sign(d[e]))),ci95_basic=[float(max(-2,d[e]-hi[e])),float(min(2,d[e]-lo[e]))],
          ci95_simultaneous_maxT=[float(max(-2,d[e]-crit*se[e])),float(min(2,d[e]+crit*se[e]))],
          p=float(ep[e]),p_fwer_maxT=float(adj[e]),p_holm=float(holm[e]),q_bh_exploratory=float(bh[e])))
    blocks=[]; nullsq=null**2; obsq=obs**2
    for g,h in combinations(GROUPS,2):
        ids=np.array([i for i,(j,l) in enumerate(pairs) if {a.feature_groups[j],a.feature_groups[l]}=={g,h}],int)
        if not len(ids): raise ValueError(f'No eligible edges in {g}--{h}')
        t=float(np.mean(obsq[ids])); p=float(di_empirical(nullsq[:,ids].mean(axis=1),t))
        blocks.append(dict(systems=[g,h],n_edges=len(ids),mean_squared_correlation_difference=float(np.mean(d[ids]**2)),statistic=t,p=p))
    for b,p in zip(blocks,di_adjust_p([b['p'] for b in blocks],'holm')): b['p_holm']=float(p)
    glob=float(np.mean(obsq)); gp=float(di_empirical(nullsq.mean(axis=1),glob))
    return dict(variant=variant,n=len(y),class_counts=[int((y==k).sum()) for k in (0,1)],n_edges=len(d),
         excluded_edges=[[a.feature_names[j],a.feature_names[l]] for j,l in ij[~valid]],dropped_labs=sorted(set(cohort.X.columns)-set(a.feature_names)),
         lab_names=list(a.feature_names),context_names=list(a.context_names),bootstrap_replicates=B,bootstrap_attempts=attempts,
         global_test=dict(statistic=glob,p=gp,mean_squared_correlation_difference=float(np.mean(d*d)),maxT_critical_95=crit),
         modules=sorted(blocks,key=lambda z:z['p_holm']),edges=sorted(edges,key=lambda z:(z['p_fwer_maxT'],z['p'])),
         n_edges_fwer=int(np.count_nonzero(adj<=.05)),n_edges_bh_exploratory=int(np.count_nonzero(bh<=.05)),
         n_modules_holm=sum(b['p_holm']<=.05 for b in blocks),elapsed_seconds=time.perf_counter()-start)


def di_reference(cohort,report,path):
    if path is None: return 'No historical reference; inference unchanged.'
    ref=json.loads(Path(path).read_text(encoding='utf-8'))
    if ref.get('status')!='PASS_MULTICLASSIFIER_NETWORK_COMPARISON': raise ValueError('Expected multiclassifier summary')
    seed=int(ref['seed']); y=cohort.y; folds=np.full(len(y),-1,int)
    for f,(_,te) in enumerate(stratified_splits(y,N_FOLDS,seed),1): folds[te]=f
    order=np.random.default_rng(seed+1000).permutation(len(y))
    if ref['oof']['y']!=y[order].tolist() or ref['oof']['fold']!=folds[order].tolist(): raise ValueError('Historical labels/folds mismatch')
    freq={v:{tuple(x['edge']):x['folds'] for x in entries} for v,entries in ref['edge_fold_frequency'].items()}
    for e in report['analyses']['Pearson']['edges']:
        e['historical_selection_frequency']={v:int(f.get(tuple(e['edge']),0)) for v,f in freq.items()}
    report['historical_cross_classifier_summary']=ref['cross_classifier_summary']
    return 'Labels/folds matched; historical frequency is descriptive only, not used for testing. Earlier workbook identity not verified.'


def di_main():
    import hashlib
    from data import find_workbook
    p=argparse.ArgumentParser(description='Formal differential correlation inference: centered within-group patient bootstrap')
    p.add_argument('--file',type=Path); p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_inference_summary.json'))
    p.add_argument('--reference',type=Path); p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--bootstrap',type=int,default=9999); p.add_argument('--sensitivity-bootstrap',type=int,default=1999)
    args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient')
    if min(args.bootstrap,args.sensitivity_bootstrap)<199: p.error('At least 199 resamples required; small counts for smoke tests only')
    ref=args.reference or (Path('experiment_multiclassifier_summary.json') if Path('experiment_multiclassifier_summary.json').is_file() else None)
    if (ref is not None and ref.resolve()==args.output.resolve()) or (args.output.name.startswith('experiment_') and args.output.name.endswith('.json') and args.output.name!='experiment_inference_summary.json' and args.output.exists()): p.error('Do not overwrite prior experiments')
    report=dict(experiment='Formal differential physiological correlation inference',seed=args.seed,alpha=.05,analyses={},
      settings=dict(primary='Pearson',bootstrap=args.bootstrap,sensitivity_bootstrap=args.sensitivity_bootstrap,min_pair_per_group=DC_MIN_PAIR,context_ridge=1.,winsor_quantiles=[.01,.99],primary_global='mean squared SE-standardized differences across all eligible edges',primary_module_adjustment='Holm across 15 cross-system blocks',primary_edge_adjustment='single-step centered bootstrap maxT across all eligible edges'),
      notes=['Stage I/II vs III. Common context slopes estimated within classes with separate class intercepts and ridge=1. Refit slopes each resample; fixed cohort-level units and context coding. Pairwise observed correlations without imputation. Residual marginal correlation, not conditional independence or causal effect.',
             'Independent within-group patient bootstrap, fixed group sizes. Center differences at observed estimate to approximate joint null error law; fixed bootstrap SEs. Global and module statistics average squared standardized contrasts; unstandardized squared differences are descriptive and include sampling noise. Edge maxT gives approximate simultaneous inference; Holm p and exploratory BH q also reported. No label permutation. Approximate finite-sample validity, not an exact test.',
             'All eligible pairs tested, not just historical selected edges. Global, module, edge families reported separately; no overall joint FWER across levels. Four sensitivities are robustness checks, not independent confirmation. Spearman uses exact pair-specific ranks of adjusted residuals. Winsorization pooled 1/99 percentiles refitted per draw. Complete cases exclude any missing lab. Informative missingness may bias available-case correlations.',
             'Single surgical cohort already explored; adjustment cannot undo prior data-driven study choices. Timing and duplicate lab columns need clinical verification. No classifier refit or causal claim.'])
    try:
        workbook=args.file or find_workbook(); cohort=load_cohort(workbook,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit['measurement_timing_verified'],workbook_sha256=hashlib.sha256(Path(workbook).read_bytes()).hexdigest(),versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),complete_case_by_class=cohort.audit['complete_case_by_class'],duplicate_lab_header_checks=cohort.audit['duplicate_lab_header_checks'],reduced_bootstrap_warning=(args.bootstrap<9999 or args.sensitivity_bootstrap<1999))
        with threadpool_limits(limits=1):
            for i,v in enumerate(DI_VARIANTS):
                try: result=di_analyze(cohort,v,args.bootstrap if i==0 else args.sensitivity_bootstrap,args.seed+17001+i)
                except Exception as exc:
                    if i==0: raise
                    report['analyses'][v]=dict(status='FAIL',blocker=f'{type(exc).__name__}: {exc}'); print(v,report['analyses'][v],flush=True); continue
                result['status']='PASS'; report['analyses'][v]=result
                print(f'{v}: n={result["n"]}, global p={result["global_test"]["p"]:.5g}, modules Holm={result["n_modules_holm"]}, edges maxT={result["n_edges_fwer"]}',flush=True)
        try: report['reference_status']=di_reference(cohort,report,ref)
        except (ValueError,KeyError,TypeError,OSError) as exc: report['reference_status']=f'not attached: {exc}'
        report['status']='PASS_DIFFERENTIAL_NETWORK_INFERENCE' if all(v['status']=='PASS' for v in report['analyses'].values()) else 'PARTIAL_DIFFERENTIAL_NETWORK_INFERENCE'
    except Exception as exc:
        report['status']='FAIL_DIFFERENTIAL_NETWORK_INFERENCE'; report['blocker']=f'{type(exc).__name__}: {exc}'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status'].startswith('FAIL'): raise SystemExit(2)


# --- Clinical discriminative value of differential physiological biomarkers ---
BM_MODULES = (('inflammation','liver'), ('liver','renal_metabolic'))
BM_VARIANTS = ('Raw', 'Inflammation-Liver', 'Liver-Renal', 'Combined Network',
               'Statistically Selected', 'Matched Inflammation-Liver',
               'Matched Liver-Renal', 'Matched Combined', 'Matched Statistical')
BM_MATCH = dict(zip(BM_VARIANTS[1:5], BM_VARIANTS[5:]))
BM_NAMES = tuple(f'{f} | {v}' for f in MC_FAMILIES for v in BM_VARIANTS)
BM_K = 5  # fixed per module; not optimized against the inspected cohort


def bm_prepare(train,test,B,seed):
    """Discover features entirely within training. Full-cohort module identities
    are exploratory hypotheses, never use full-cohort estimates or edge lists.
    Formal statistical selection uses the previously fixed Pearson/MaxT method.
    """
    pack=mc_prepare(train,test)
    inf=di_analyze(train,'Pearson',B,seed)
    records={tuple(e['edge']):e for e in inf['edges']}
    if not set(pack['names'])==set(inf['lab_names']): raise RuntimeError('Inference and classifier lab mismatch')
    stat={}
    for i,(j,l) in enumerate(pack['ij']):
        key=(pack['names'][j],pack['names'][l]); e=records.get(key)
        if e is not None:
            if pack['valid'][i] and not np.allclose([e['rho_nonsevere'],e['rho_severe']],pack['corr'][:,i],atol=1e-9,rtol=0):
                raise RuntimeError('Inference/feature network mismatch')
            stat[i]=e
    selections={'Raw':np.empty(0,int)}
    for v,block in zip(BM_VARIANTS[1:3],BM_MODULES):
        selections[v]=np.asarray([i for i in pack['net_order'] if {pack['groups'][j] for j in pack['ij'][i]}==set(block)][:BM_K],int)
    selections['Combined Network']=np.concatenate([selections[v] for v in BM_VARIANTS[1:3]])
    # No unadjusted p-value fallback, no minimum edge count, no use of outer labels.
    significant=[i for i,e in stat.items() if e['p_fwer_maxT']<=.05]
    unusable=[i for i in significant if not pack['valid'][i]]
    if unusable: raise RuntimeError('Significant edges lack usable product representation')
    selections['Statistically Selected']=np.array(sorted(significant,key=lambda i:(stat[i]['p_fwer_maxT'],stat[i]['p'],i)),int)
    for v,w in BM_MATCH.items(): selections[w]=pack['unguided_order'][:len(selections[v])].copy()
    for v,w in BM_MATCH.items():
        if len(selections[v])!=len(selections[w]): raise RuntimeError('Unmatched number of edges')
    pack['bm_selections']=selections; pack['bm_stats']=stat
    pack['bm_inference']=dict(global_test=inf['global_test'],modules=inf['modules'],n_edges_fwer=inf['n_edges_fwer'],n_edges=inf['n_edges'],bootstrap_replicates=B,bootstrap_attempts=inf['bootstrap_attempts'])
    return pack


def bm_predict(pack,family,variant,components,seed,xgb_class,tp_factory):
    # Reuse the tested classifier code exactly, with a locally specified ordering.
    ids=pack['bm_selections'][variant]
    if not len(ids):
        p,_=mc_predict(pack,family,'Raw',None,None,components,seed,xgb_class,tp_factory)
    else:
        local=dict(pack); local['net_order']=ids
        p,actual=mc_predict(local,family,'Differential',len(ids),None,components,seed,xgb_class,tp_factory)
        if not np.array_equal(ids,actual): raise RuntimeError('Biomarker selection mismatch')
    return p


def bm_raw_pls_components(train,seed,xgb_class):
    # Only raw-input PLS component selection; hold fixed across all variants.
    # Hence no inner resampling of network discovery is needed for this experiment.
    inner=[mc_prepare(train.subset(it),train.subset(iv)) for it,iv in stratified_splits(train.y,DC_INNER,seed)]
    scores=[]
    for c in DC_COMPONENTS:
        a=[float(roc_auc_score(p['yt'],mc_predict(p,'PLS-DA','Raw',None,None,c,SEED,xgb_class,None)[0])) for p in inner]
        scores.append(dict(n_components=c,fold_AUROC=a,mean_AUROC=float(np.mean(a))))
    return max(scores,key=lambda a:a['mean_AUROC'])['n_components'],scores


def bm_auc_bootstrap(y,folds,oof,comparisons,B,seed):
    """Fixed-OOF paired stratified bootstrap; not refitting or confirmatory inference.
    Use midrank U-statistic with ties; same patient resamples for every model.
    """
    from scipy.stats import rankdata
    rng=np.random.default_rng(seed); y=np.asarray(y); folds=np.asarray(folds)
    groups=[np.flatnonzero((folds==f)&(y==k)) for f in sorted(set(folds)) for k in (0,1)]
    names=list(oof); p=np.column_stack([oof[k] for k in names]); n1=int(y.sum()); n0=len(y)-n1
    # Chunk to keep memory small; resample each group at its observed size.
    a=np.empty((B,len(names))); start=0
    while start<B:
        m=min(64,B-start)
        ix=np.concatenate([rng.choice(g,size=(m,len(g)),replace=True) for g in groups],axis=1)
        vals=p[ix]; ranks=rankdata(vals,axis=1,method='average'); yy=y[ix]
        a[start:start+m]=((ranks*yy[:,:,None]).sum(axis=1)-n1*(n1+1)/2)/(n1*n0)
        start+=m
    pos={n:i for i,n in enumerate(names)}; result={}
    for v,w in comparisons:
        delta=np.column_stack([a[:,pos[f'{f} | {v}']]-a[:,pos[f'{f} | {w}']] for f in MC_FAMILIES])
        result[f'{v} minus {w}']=dict(per_classifier={f:np.quantile(delta[:,i],[.025,.975]).tolist() for i,f in enumerate(MC_FAMILIES)},mean_ci95=np.quantile(delta.mean(axis=1),[.025,.975]).tolist())
    return result


def bm_evaluate(cohort,seed,report,xgb_class,tp_factory,B=1999,ci_B=2000):
    from collections import Counter
    y=cohort.y; n=len(y); folds=np.full(n,-1,int); oof={name:np.full(n,np.nan) for name in BM_NAMES}
    for f,(tr,te) in enumerate(stratified_splits(y,N_FOLDS,seed),1):
        start=time.perf_counter(); train,test=cohort.subset(tr),cohort.subset(te)
        if np.intersect1d(tr,te).size or np.any(folds[te]!=-1): raise RuntimeError('Outer overlap')
        components,search=bm_raw_pls_components(train,seed+f,xgb_class)
        full=bm_prepare(train,test,B,seed+19000+f)
        edges={}; fm={}; timing={}; reuse={}
        for v in BM_VARIANTS:
            ids=full['bm_selections'][v]
            edges[v]=[dict(edge=[full['names'][j],full['names'][l]],systems=[full['groups'][j],full['groups'][l]],
                 difference=float(full['d'][i]),rho_nonsevere=float(full['corr'][0,i]),rho_severe=float(full['corr'][1,i]),
                 discriminative_score=float(full['u'][i]),pair_counts=full['counts'][:,i].tolist(),
                 p_fwer_maxT=full['bm_stats'][i]['p_fwer_maxT'] if i in full['bm_stats'] else None)
                 for i in ids for j,l in [full['ij'][i]]]
        for family in MC_FAMILIES:
            cache={}
            for v in BM_VARIANTS:
                name=f'{family} | {v}'; t=time.perf_counter()
                # Canonical ordering for identical sets? Preserve order used by model;
                # identical ordered lists are exactly identical designs.
                key=tuple(full['bm_selections'][v].tolist())
                if key in cache: p,source=cache[key]; reuse[name]=source
                else:
                    p=bm_predict(full,family,v,components,seed,xgb_class,tp_factory); cache[key]=(p,name)
                fm[name]=metrics(test.y,p); oof[name][te]=p; timing[name]=round(time.perf_counter()-t,3)
        folds[te]=f
        report['folds'].append(dict(fold=f,train_n=len(tr),test_n=len(te),dropped=full['dropped'],
             n_edges={v:len(edges[v]) for v in BM_VARIANTS},selected_edges=edges,training_inference=full['bm_inference'],
             raw_PLS_components=components,raw_PLS_inner_search=search,metrics=fm,reused_identical_designs=reuse,
             elapsed_seconds=time.perf_counter()-start,model_seconds=timing))
        print(f'Fold {f}/{N_FOLDS} | maxT edges={len(edges["Statistically Selected"])} | '+ ' | '.join(f'{k}: '+ '/'.join(f'{fm[k+" | "+v]["AUROC"]:.3f}' for v in BM_VARIANTS[:5]) for k in MC_FAMILIES),flush=True)
    if np.any(folds<1) or any(not np.isfinite(p).all() for p in oof.values()): raise RuntimeError('Incomplete OOF')
    pooled={name:metrics(y,p) for name,p in oof.items()}; report['pooled_oof_metrics']=pooled
    report['fold_mean_sd']={name:{key:dict(mean=float(np.mean([f['metrics'][name][key] for f in report['folds']])),sd=float(np.std([f['metrics'][name][key] for f in report['folds']],ddof=1))) for key in pooled[name] if key not in ('TN','FP','FN','TP')} for name in BM_NAMES}
    order=np.random.default_rng(seed+1000).permutation(n)
    report['oof']=dict(order='shuffled aligned rows, not source workbook order',y=y[order].tolist(),fold=folds[order].tolist(),probabilities={k:v[order].tolist() for k,v in oof.items()})
    comparisons=[(v,'Raw') for v in BM_VARIANTS[1:5]]+list(BM_MATCH.items())
    keys=('AUROC','AUPRC','Balanced_Accuracy','Sensitivity','Specificity','Brier')
    report['paired_increment']={}; report['cross_classifier_summary']={}
    cis=bm_auc_bootstrap(y,folds,oof,comparisons,ci_B,seed+22000)
    for v,w in comparisons:
        label=f'{v} minus {w}'
        diffs={f:{k:(pooled[f'{f} | {v}'][k]-pooled[f'{f} | {w}'][k])*(-1 if k=='Brier' else 1) for k in keys} for f in MC_FAMILIES}
        report['paired_increment'][label]=diffs
        report['cross_classifier_summary'][label]={k:dict(mean=float(np.mean([d[k] for d in diffs.values()])),n_improved=sum(d[k]>1e-12 for d in diffs.values())) for k in keys}
        report['cross_classifier_summary'][label]['AUROC']['fixed_oof_bootstrap_ci95']=cis[label]['mean_ci95']
    report['fixed_oof_bootstrap_auroc_ci95']=cis
    report['edge_fold_frequency']={v:[dict(edge=list(edge),folds=count) for edge,count in Counter(tuple(e['edge']) for f in report['folds'] for e in f['selected_edges'][v]).most_common()] for v in BM_VARIANTS[1:]}
    report['statistical_selection_coverage']=dict(folds_with_edges=sum(f['n_edges']['Statistically Selected']>0 for f in report['folds']),test_patients_with_edges=sum(f['test_n'] for f in report['folds'] if f['n_edges']['Statistically Selected']>0))


def bm_reference(report,inference_path,classification_path,workbook_hash):
    # Strict identity with the prior inference workbook; no use of its estimates for fitting.
    if inference_path is not None:
        ref=json.loads(Path(inference_path).read_text(encoding='utf-8'))
        if ref.get('status')!='PASS_DIFFERENTIAL_NETWORK_INFERENCE' or ref.get('workbook_sha256')!=workbook_hash or ref.get('seed')!=report['seed']:
            raise ValueError('Inference reference status, seed or workbook SHA256 mismatch')
        p=ref['analyses']['Pearson']; report['historical_inference']=dict(global_test=p['global_test'],modules=p['modules'],significant_edges=[e for e in p['edges'] if e['p_fwer_maxT']<=.05],workbook_identity_verified=True)
    if classification_path is not None:
        ref=json.loads(Path(classification_path).read_text(encoding='utf-8'))
        if ref.get('status')!='PASS_MULTICLASSIFIER_NETWORK_COMPARISON' or ref.get('seed')!=report['seed'] or any(ref['oof'][k]!=report['oof'][k] for k in ('y','fold')):
            raise ValueError('Historical multiclassifier reference mismatch')
        report['historical_multiclassifier_metrics']=ref['pooled_oof_metrics']; report['unchanged_baseline_metrics']=ref.get('unchanged_baseline_metrics',{})
        report['raw_reference_max_probability_difference']={f:float(np.max(np.abs(np.array(ref['oof']['probabilities'][f'{f} | Raw'])-np.array(report['oof']['probabilities'][f'{f} | Raw'])))) for f in MC_FAMILIES}
    return 'References checked; prior classification workbook not cryptographically verified; no reference estimates used for prediction.'


def bm_main():
    import hashlib
    import importlib.metadata as md
    from data import find_workbook
    p=argparse.ArgumentParser(description='Clinical Discriminative Value of Differential Physiological Biomarkers')
    p.add_argument('--file',type=Path); p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_biomarker_summary.json'))
    p.add_argument('--reference',type=Path,help='Previous inference summary')
    p.add_argument('--classification-reference',type=Path,help='Previous multiclassifier summary')
    p.add_argument('--seed',type=int,default=SEED); p.add_argument('--bootstrap',type=int,default=1999)
    p.add_argument('--ci-bootstrap',type=int,default=2000)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu'); p.add_argument('--threads',type=int,default=4)
    p.add_argument('--n-estimators',type=int,default=4); p.add_argument('--model-path',type=Path)
    args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient')
    if min(args.bootstrap,args.ci_bootstrap)<199: p.error('At least 199 resamples (small counts for smoke tests only)')
    if min(args.threads,args.n_estimators)<1: p.error('Positive threads and estimators required')
    if args.model_path is not None and not args.model_path.is_file(): p.error('Checkpoint path does not exist')
    ref=args.reference or (Path('experiment_inference_summary.json') if Path('experiment_inference_summary.json').is_file() else None)
    cref=args.classification_reference or (Path('experiment_multiclassifier_summary.json') if Path('experiment_multiclassifier_summary.json').is_file() else None)
    if any(r is not None and r.resolve()==args.output.resolve() for r in (ref,cref)) or (args.output.exists() and args.output.name!='experiment_biomarker_summary.json'):
        p.error('Do not overwrite existing historical files')
    report=dict(experiment='Clinical Discriminative Value of Differential Physiological Biomarkers',seed=args.seed,n_folds=N_FOLDS,threshold=THRESHOLD,folds=[],
        settings=dict(families=MC_FAMILIES,variants=BM_VARIANTS,exploratory_modules=BM_MODULES,edges_per_module=BM_K,statistical_selection='training-only Pearson centered bootstrap MaxT across all eligible pairs, alpha=.05; no significance fallback',bootstrap_per_outer_fold=args.bootstrap,ci_bootstrap=args.ci_bootstrap,PLS_components=DC_COMPONENTS,PLS_component_selection='raw-only inner CV, shared across all variants',classifier_settings={k:parameters(args.seed)[k] for k in MC_FAMILIES if k not in ('PLS-DA','TabPFN')},tabpfn=dict(version=TP_VERSION,device=args.device,n_estimators=args.n_estimators,threads=args.threads,model_path=args.model_path.name if args.model_path else 'official v2 default')),
        notes=['The two module identities were discovered using this same full cohort. Module-focused branches and matched comparisons are exploratory, not unbiased confirmatory estimates. Each fold selects its top five eligible absolute Pearson differences within each module using training data only; combined uses their union. No full-cohort edge list, coefficients, or p-values used for classification.',
               'Statistically Selected uses all training-fold edges passing single-step centered bootstrap MaxT at .05; no lower threshold or top-K fallback. Empty selections reuse Raw predictions exactly. Matched controls use global discriminative residual ranking, with identical edge counts; overlap with network edges allowed. Identical ordered designs are fitted once and reused.',
               'PLS components chosen on raw features in inner three-fold CV and shared across branches. Other classifiers fixed to earlier parameters. No network-feature hyperparameter selection. Preprocessing, residual products and statistical tests fitted solely on outer training patients. Missing products use training mean; no true test stage used in prediction.',
               'Positive Brier increment denotes lower error. Fixed-OOF paired stratified bootstrap intervals are exploratory, conditional on fitted models; no refitting, adjustment for multiple model comparisons or previous study choices. Six classifiers are not independent replications. Pooled metrics and fold means both reported.',
               'Single previously explored surgical cohort; no causal or prospective claim. Candidate-specific regression, data-quality and clinical decision analyses are separate subsequent work. Laboratory timing unverified.'])
    try:
        workbook=args.file or find_workbook(); whash=hashlib.sha256(Path(workbook).read_bytes()).hexdigest()
        if ref is not None:
            prior=json.loads(ref.read_text(encoding='utf-8'))
            if prior.get('status')!='PASS_DIFFERENTIAL_NETWORK_INFERENCE' or prior.get('workbook_sha256')!=whash or prior.get('seed')!=args.seed: raise ValueError('Inference workbook identity/status/seed mismatch; check input before running')
        import xgboost
        version=md.version('tabpfn')
        if version!=TP_VERSION: raise RuntimeError(f'Expected tabpfn=={TP_VERSION}; found {version}')
        import torch
        from tabpfn import TabPFNClassifier
        torch.set_num_threads(args.threads)
        if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        def factory(cat,seed):
            kw=dict(device=args.device,n_estimators=args.n_estimators,random_state=seed,categorical_features_indices=cat)
            if args.model_path is not None: kw['model_path']=args.model_path
            return TabPFNClassifier(**kw)
        cohort=load_cohort(workbook,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False),workbook_sha256=whash,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,xgboost=xgboost.__version__,tabpfn=version,torch=str(torch.__version__)),reduced_bootstrap_warning=(args.bootstrap<1999 or args.ci_bootstrap<2000))
        # Verify cohort/partition before fitting, if the previous classification reference is supplied.
        if cref is not None:
            prev=json.loads(cref.read_text(encoding='utf-8')); fs=np.full(len(cohort.y),-1,int)
            for f,(_,te) in enumerate(stratified_splits(cohort.y,N_FOLDS,args.seed),1): fs[te]=f
            order=np.random.default_rng(args.seed+1000).permutation(len(fs))
            if prev.get('status')!='PASS_MULTICLASSIFIER_NETWORK_COMPARISON' or prev.get('seed')!=args.seed or prev['oof']['y']!=cohort.y[order].tolist() or prev['oof']['fold']!=fs[order].tolist(): raise ValueError('Historical classification labels/folds mismatch')
        with threadpool_limits(limits=args.threads): bm_evaluate(cohort,args.seed,report,xgboost.XGBClassifier,factory,args.bootstrap,args.ci_bootstrap)
        report['reference_status']=bm_reference(report,ref,cref,whash)
        report['status']='PASS_CLINICAL_BIOMARKER_COMPARISON'
    except Exception as exc:
        report['status']='FAIL_CLINICAL_BIOMARKER_COMPARISON'; report['blocker']=f'{type(exc).__name__}: {exc}'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status']!='PASS_CLINICAL_BIOMARKER_COMPARISON': raise SystemExit(2)
    for f in MC_FAMILIES:
        print(f,' | '.join(f'{v}={report["pooled_oof_metrics"][f+" | "+v]["AUROC"]:.4f}' for v in BM_VARIANTS[:5]),flush=True)


# --- Clinical characterization of differential physiological biomarkers ---
CC_PAIRS = (('ALT','GGT'),('GGT','UREA'),('ALT','UREA'),('AST','UREA'),
            ('NEUT#','AST'),('NEUT#','ALT'),('WBC','ALT'),('WBC','AST'))
CC_CONTEXT = ('age','sex','underlying_disease','drug_type')


def cc_summary(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    if not len(x): return dict(n=0,median=None,q1=None,q3=None,mean=None,sd=None)
    q=np.quantile(x,[.25,.5,.75])
    return dict(n=len(x),median=float(q[1]),q1=float(q[0]),q3=float(q[2]),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else None)


def cc_group_summary(x,y):
    from scipy.stats import mannwhitneyu
    x=np.asarray(x,float); a=x[(y==0)&np.isfinite(x)]; b=x[(y==1)&np.isfinite(x)]
    out=dict(nonsevere=cc_summary(a),severe=cc_summary(b),missing_nonsevere=int((y==0).sum()-len(a)),missing_severe=int((y==1).sum()-len(b)),p_mann_whitney=None,rank_biserial=None)
    if min(len(a),len(b))>0:
        u=mannwhitneyu(b,a,alternative='two-sided',method='asymptotic')
        out.update(p_mann_whitney=float(u.pvalue),rank_biserial=float(2*u.statistic/(len(a)*len(b))-1))
    return out


def cc_context_matrix(cohort,idx):
    # Complete context rows only. Reference categories chosen by frequency, not outcome.
    c=cohort.C.iloc[idx]; age=c.age.to_numpy(float); cols=[np.ones(len(idx))]; names=['intercept']; refs={}
    if age.std()>1e-10: cols.append((age-age.mean())/age.std()); names.append('age')
    for k in CC_CONTEXT[1:]:
        counts=c[k].value_counts(); levels=sorted(counts.index,key=lambda v:(-int(counts[v]),str(v)))
        refs[k]=str(levels[0])
        for v in levels[1:]: cols.append((c[k]==v).to_numpy(float)); names.append(f'{k}={v}')
    # Remove only redundant nuisance columns, retaining the intercept.
    keep=[]; dropped=[]
    for j in range(len(cols)):
        if np.linalg.matrix_rank(np.column_stack([cols[k] for k in keep+[j]]))>len(keep): keep.append(j)
        else: dropped.append(names[j])
    return np.column_stack([cols[j] for j in keep]),[names[j] for j in keep],refs,dropped


def cc_fit(X,y):
    """Unpenalized logistic MLE; reject separated or numerically unidentified fits."""
    from scipy.optimize import minimize, linprog
    n,p=X.shape; y=np.asarray(y,float)
    if min(int(y.sum()),int(n-y.sum()))<15 or n<=p+1: return dict(status='NOT_ESTIMABLE',reason='insufficient class size or residual degrees of freedom')
    if np.linalg.matrix_rank(X)!=p: return dict(status='NOT_ESTIMABLE',reason='rank deficient design')
    # Existence check for complete/quasi-complete separation: all signed margins
    # nonnegative, at least one positive. Bounded coefficients fix scale only.
    A=(2*y-1)[:,None]*X
    lp=linprog(-A.sum(axis=0),A_ub=-A,b_ub=np.zeros(n),bounds=[(-1,1)]*p,method='highs')
    if not lp.success: return dict(status='NOT_ESTIMABLE',reason='separation diagnostic failed')
    if -lp.fun>1e-7: return dict(status='NOT_ESTIMABLE',reason='complete or quasi-complete separation')
    def objective(b):
        eta=X@b; return float(np.sum(np.logaddexp(0,eta)-y*eta)),X.T@(expit(eta)-y)
    def hess(b):
        pr=expit(X@b); return X.T@((pr*(1-pr))[:,None]*X)
    fit=minimize(objective,np.zeros(p),jac=True,hess=hess,method='trust-exact',options={'gtol':1e-8,'maxiter':300})
    b=fit.x; loss,g=objective(b); H=hess(b)
    if not np.isfinite(b).all() or np.max(np.abs(g))>1e-5 or np.linalg.cond(H)>1e10:
        return dict(status='NOT_ESTIMABLE',reason='MLE nonconvergence or ill-conditioned information')
    V=np.linalg.inv(H)
    return dict(status='PASS',b=b,V=V,ll=-loss,p=p,prob=expit(X@b),gradient_max=float(np.max(np.abs(g))),condition_number=float(np.linalg.cond(H)))


def cc_effect(fit,j):
    from scipy.stats import norm
    b=float(fit['b'][j]); se=float(np.sqrt(fit['V'][j,j])); ci=[b-1.95996398454*se,b+1.95996398454*se]
    def safe_exp(x): return float(np.exp(x)) if x<709 else None
    return dict(beta=b,se=se,OR=safe_exp(b),OR_ci95=[safe_exp(x) for x in ci],p_wald=float(2*norm.sf(abs(b/se))))


def cc_lrt(a,b):
    from scipy.stats import chi2
    stat=max(0.,2*(b['ll']-a['ll'])); df=b['p']-a['p']
    return dict(statistic=stat,df=df,p_lrt=float(chi2.sf(stat,df)))


def cc_adjust(rows,key='p_lrt'):
    # Keep the entire prespecified family; unestimable tests contribute p=1,
    # but retain null reported p-values instead of treating them as observed.
    p=np.array([r.get(key) if r.get(key) is not None else 1. for r in rows])
    holm=di_adjust_p(p,'holm'); bh=di_adjust_p(p,'bh')
    for r,h,q in zip(rows,holm,bh):
        r['p_holm']=float(h) if r.get(key) is not None else None
        r['q_bh_exploratory']=float(q) if r.get(key) is not None else None


def cc_scale(cohort,labs):
    x=cohort.X[list(labs)].to_numpy(float)
    valid=np.isfinite(x).all(axis=1)&cohort.C[list(CC_CONTEXT)].notna().all(axis=1).to_numpy()
    if not valid.any(): return None
    mu=x[valid].mean(axis=0); sd=x[valid].std(axis=0)
    if np.any(sd<1e-10): return None
    return mu,sd


def cc_models(cohort,labs,subset=None,scale=None,winsor=False,quadratic=False,drop_influential=False):
    """Same complete patients in nested models; no imputed lab values."""
    x=cohort.X[list(labs)].to_numpy(float); y=cohort.y
    valid=np.isfinite(x).all(axis=1)&cohort.C[list(CC_CONTEXT)].notna().all(axis=1).to_numpy()
    if subset is not None: valid &= subset
    idx=np.flatnonzero(valid); yy=y[idx]; n=len(idx)
    out=dict(labs=list(labs),n=n,n_nonsevere=int((yy==0).sum()),n_severe=int((yy==1).sum()),excluded=int((np.ones(len(y),bool) if subset is None else subset).sum()-n),status='NOT_ESTIMABLE',p_lrt=None)
    if scale is None or min(out['n_nonsevere'],out['n_severe'])<15:
        out['reason']='insufficient complete patients in either class or zero variance'; return out
    mu,sd=scale; xx=x[idx].copy()
    if winsor: xx=np.clip(xx,*np.quantile(xx,[.01,.99],axis=0))
    z=(xx-mu)/sd; C,names,refs,dropped=cc_context_matrix(cohort,idx)
    main=np.column_stack([C,z]); inter=None
    if len(labs)==1: X0=C; X1=main
    else:
        X0=np.column_stack([main,z*z]) if quadratic else main
        X1=np.column_stack([X0,z[:,0]*z[:,1]])
    f0=cc_fit(X0,yy); f1=cc_fit(X1,yy)
    if f0['status']!='PASS' or f1['status']!='PASS':
        out.update(reason={'reduced':f0.get('reason'),'full':f1.get('reason')}); return out
    if drop_influential:
        # Approximate one-case deletion DFBETA, used only to rank influence.
        pr=f1['prob']; V=f1['V']; h=pr*(1-pr)*np.einsum('ij,jk,ik->i',X1,V,X1)
        dfbeta=(X1@V[:,-1])*(yy-pr)/np.maximum(1-h,1e-6)/np.sqrt(V[-1,-1])
        k=max(1,int(np.ceil(.01*n))); omit=np.argsort(-np.abs(dfbeta),kind='stable')[:k]
        keep=valid.copy(); keep[idx[omit]]=False
        res=cc_models(cohort,labs,keep,scale,quadratic=quadratic)
        res.update(n_removed_influence=k,removed_nonsevere=int((yy[omit]==0).sum()),removed_severe=int((yy[omit]==1).sum()),max_abs_approx_DFBETA=float(np.max(np.abs(dfbeta))))
        return res
    out.update(status='PASS',context_reference=refs,dropped_redundant_context=dropped,context_terms=names,scale_mean=mu.tolist(),scale_sd=sd.tolist(),n_parameters_full=f1['p'],events_per_parameter=float(min(out['n_nonsevere'],out['n_severe'])/max(f1['p']-1,1)),log_likelihood_reduced=f0['ll'],log_likelihood_full=f1['ll'],effect=cc_effect(f1,-1),**cc_lrt(f0,f1))
    if len(labs)==2:
        if not quadratic:
            out['main_effects_at_other_mean']={lab:cc_effect(f1,len(names)+j) for j,lab in enumerate(labs)}
        else:
            out['quadratic_main_effect_coefficients']={lab:dict(linear=float(f1['b'][len(names)+j]),quadratic=float(f1['b'][len(names)+2+j])) for j,lab in enumerate(labs)}
        # Descriptive residual correlations on the same pair-complete sample.
        r=di_adjust(xx,C[:,1:],yy); rho,_=di_correlations(r,yy,np.array([[0,1]]))
        out['adjusted_pair_correlations']={'nonsevere':float(rho[0,0]) if np.isfinite(rho[0,0]) else None,'severe':float(rho[1,0]) if np.isfinite(rho[1,0]) else None,'difference':float(rho[1,0]-rho[0,0]) if np.isfinite(rho).all() else None}
    return out


def cc_characterize(cohort,report):
    from data import LAB_SPECS
    from scipy.stats import chi2_contingency, fisher_exact
    y=cohort.y; labs=list(cohort.X.columns); logs={k for k,_,_,lg in LAB_SPECS if lg}
    report['patient_characteristics']={'age':cc_group_summary(cohort.C.age,y),'categorical':{}}
    for k in CC_CONTEXT[1:]:
        s=cohort.C[k]; levels=sorted(s.dropna().unique(),key=str); counts=np.array([[(s[y==g]==v).sum() for v in levels] for g in (0,1)],int)
        row=dict(levels=[str(v) for v in levels],counts_nonsevere=counts[0].tolist(),counts_severe=counts[1].tolist(),missing_nonsevere=int(s[y==0].isna().sum()),missing_severe=int(s[y==1].isna().sum()),p=None,test=None)
        if len(levels)>1 and np.all(counts.sum(axis=1)>0):
            chi,p,_,expected=chi2_contingency(counts,correction=False)
            if np.all(expected>=5): row.update(p=float(p),test='Pearson chi-square')
            elif len(levels)==2: row.update(p=float(fisher_exact(counts).pvalue),test='Fisher exact')
            else: row['test']='not reported: sparse multiway table'
        report['patient_characteristics']['categorical'][k]=row
    desc=[]; single=[]
    for lab in labs:
        x=cohort.X[lab].to_numpy(float); x=np.expm1(x) if lab in logs else x
        desc.append(dict(lab=lab,**cc_group_summary(x,y)))
        single.append(cc_models(cohort,(lab,),scale=cc_scale(cohort,(lab,))))
    cc_adjust(desc,'p_mann_whitney'); cc_adjust(single)
    report['laboratory_descriptive']=desc; report['adjusted_single_lab']=single
    primary=[]; nonlinear=[]; sensitivity={k:[] for k in ('winsorized','stage_II_III','malignancy_only','drug_bisphosphonate_only','drug_denosumab_only','drug_both_only','exclude_high_influence')}
    disease=cohort.C.underlying_disease.astype(str); drug=cohort.C.drug_type.astype(str)
    masks={'stage_II_III':cohort.stage!=1,'malignancy_only':disease.isin(['2','3','4','5','6','7']).to_numpy(),'drug_bisphosphonate_only':(drug=='1').to_numpy(),'drug_denosumab_only':(drug=='2').to_numpy(),'drug_both_only':(drug=='3').to_numpy()}
    report['sensitivity_subgroup_counts']={k:dict(n=int(v.sum()),nonsevere=int((v&(y==0)).sum()),severe=int((v&(y==1)).sum())) for k,v in masks.items()}
    for pair in CC_PAIRS:
        scale=cc_scale(cohort,pair)
        primary.append(cc_models(cohort,pair,scale=scale)); nonlinear.append(cc_models(cohort,pair,scale=scale,quadratic=True))
        sensitivity['winsorized'].append(cc_models(cohort,pair,scale=scale,winsor=True))
        sensitivity['exclude_high_influence'].append(cc_models(cohort,pair,scale=scale,drop_influential=True))
        for k,v in masks.items(): sensitivity[k].append(cc_models(cohort,pair,subset=v,scale=scale))
    cc_adjust(primary); cc_adjust(nonlinear)
    for rows in sensitivity.values(): cc_adjust(rows)
    report.update(interaction_primary=primary,interaction_quadratic_main_effects=nonlinear,interaction_sensitivity=sensitivity,
        analysis_counts=dict(single_estimable=sum(r['status']=='PASS' for r in single),primary_estimable=sum(r['status']=='PASS' for r in primary),quadratic_estimable=sum(r['status']=='PASS' for r in nonlinear),primary_holm_significant=sum(r['p_holm'] is not None and r['p_holm']<=.05 for r in primary)))


def cc_main():
    import hashlib
    from data import find_workbook
    p=argparse.ArgumentParser(description='Clinical Characterization of Differential Physiological Biomarkers')
    p.add_argument('--file',type=Path); p.add_argument('--sheet',default='导出筛选结果'); p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--output',type=Path,default=Path('experiment_characterization_summary.json'))
    p.add_argument('--reference',type=Path,help='Previous biomarker summary (workbook identity check)'); p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient')
    if args.threads<1: p.error('Positive threads required')
    ref=args.reference or (Path('experiment_biomarker_summary.json') if Path('experiment_biomarker_summary.json').is_file() else None)
    if (ref is not None and ref.resolve()==args.output.resolve()) or (args.output.exists() and args.output.name!='experiment_characterization_summary.json'): p.error('Do not overwrite existing historical files')
    report=dict(experiment='Clinical Characterization of Differential Physiological Biomarkers',settings=dict(candidate_pairs=CC_PAIRS,context=CC_CONTEXT,primary='pair-complete unpenalized logistic MLE; context + standardized transformed labs versus same main effects + product',multiplicity='Holm within each family: 23 descriptive, 23 single lab, 8 primary pairs, 8 quadratic pairs, 8 per sensitivity; BH exploratory',min_class_count=15,winsor_quantiles=[.01,.99],influence_removal='top ceil(1% of pair-complete sample) by absolute approximate interaction DFBETA',scale='full pair-complete pooled mean/SD held fixed in sensitivity analyses'),notes=['All candidate pairs selected after prior exploration of this same cohort; even adjusted p-values are exploratory, not independent confirmation. No classifier fitting, prediction claim, causal or prospective inference.', 'Descriptive laboratory statistics on original scale (inverse log1p); regression uses data.py transforms and pooled standardization. OR per one unit of standardized lab for single-lab models; interaction OR is exp(beta_product), a ratio of conditional odds ratios for one-SD changes, not an unconditional risk ratio. Linear-model main effects at other lab mean. Quadratic-model main effect coefficients reported without discrete OR interpretation. Quadratic main effects allow curvature; not a comprehensive nonlinear model.', 'Complete observed labs and all four contexts for each nested model, same rows for reduced and full models. Reference levels based on subgroup frequencies; no outcome-dependent category pooling. Unestimable/separated/ill-conditioned models reported rather than silently penalized. Small events-per-parameter values warrant caution. Wald intervals are nominal; LRT p-values adjusted within each family. No across-family multiplicity claim.', 'Malignancy codes 2–7 and drug codes 1/2/3 follow workbook mapping. Subgroup estimates are descriptive robustness checks, not formal heterogeneity tests. Influence deletion is outcome-informed diagnostic only. Residual Pearson correlations in each regression sample are descriptive and not a repeat of full-network inference. Laboratory timing and duplicate columns require verification.'])
    try:
        workbook=Path(args.file or find_workbook()); whash=hashlib.sha256(workbook.read_bytes()).hexdigest(); report['workbook_sha256']=whash
        cohort=load_cohort(workbook,args.sheet,True)
        report.update(n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit.get('measurement_timing_verified',False),duplicate_lab_header_checks=cohort.audit.get('duplicate_lab_header_checks'),versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
        if ref is not None:
            r=json.loads(ref.read_text(encoding='utf-8'))
            if r.get('status')!='PASS_CLINICAL_BIOMARKER_COMPARISON' or r.get('workbook_sha256')!=whash or r.get('stage_counts')!=report['stage_counts']: raise ValueError('Biomarker reference status, workbook SHA256 or stage counts mismatch')
            report['reference_status']='Biomarker workbook SHA256 and stage counts matched; no historical estimates used in regressions.'
        else: report['reference_status']='No prior biomarker summary available; identity not independently checked.'
        with threadpool_limits(limits=args.threads): cc_characterize(cohort,report)
        report['status']='PASS_CLINICAL_CHARACTERIZATION'
    except Exception as exc: report.update(status='FAIL_CLINICAL_CHARACTERIZATION',blocker=f'{type(exc).__name__}: {exc}')
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status']!='PASS_CLINICAL_CHARACTERIZATION': raise SystemExit(2)
    for row in report['interaction_primary']:
        print(' — '.join(row['labs']),f"OR={row.get('effect',{}).get('OR')} | LRT p={row['p_lrt']} | Holm p={row['p_holm']} | {row['status']}",flush=True)


# --- Targeted data quality sensitivity analysis ---
DQ_OUTPUT = 'experiment_data_quality_summary.json'


def dq_variants(cohort, workbook, sheet):
    """Use original header mapping, eligible row alignment, and raw values.
    Return only in-memory variants; never edit the workbook or export rows.
    """
    from data import LAB_SPECS, load_table, numeric, header_text, parse_stage
    raw = load_table(workbook, sheet)
    eligible = raw['MRONJ分期'].map(parse_stage).isin([1, 2, 3])
    raw = raw.loc[eligible]
    if not raw.index.equals(cohort.X.index) or not np.array_equal(raw['MRONJ分期'].map(parse_stage).to_numpy(int), cohort.stage):
        raise ValueError('Raw workbook and cohort rows/stages do not align')
    specs = {k:(header_text(c), lg) for k,c,_,lg in LAB_SPECS}
    replace = cohort.subset(np.arange(len(cohort.y)))
    masked = cohort.subset(np.arange(len(cohort.y)))
    changed = np.zeros(len(cohort.y), bool)
    checks = {}
    for lab, (col, log) in specs.items():
        orig, _ = numeric(raw[col]); orig = orig.mask(orig < 0)
        x = orig.to_numpy(float)
        transformed = np.log1p(x) if log else x
        if not np.allclose(transformed, cohort.X[lab].to_numpy(float), rtol=1e-12, atol=1e-12, equal_nan=True):
            raise ValueError(f'Original selected column does not reproduce data.py: {lab}')
        duplicates = [c for c in raw if c.startswith(col+'__dup')]
        for dup in duplicates:
            alt, _ = numeric(raw[dup]); alt = alt.mask(alt < 0)
            z = alt.to_numpy(float)
            both = np.isfinite(x) & np.isfinite(z)
            disagree = both & ~np.isclose(x,z,rtol=1e-7,atol=1e-8)
            checks[lab] = dict(n_primary=int(np.isfinite(x).sum()), n_duplicate=int(np.isfinite(z).sum()), n_overlap=int(both.sum()), n_disagree=int(disagree.sum()), primary_only=int((np.isfinite(x)&~np.isfinite(z)).sum()), duplicate_only=int((~np.isfinite(x)&np.isfinite(z)).sum()))
            if len(duplicates)!=1: raise ValueError(f'Multiple alternate columns require adjudication: {lab}')
            if disagree.any() and lab not in ('ALT','AST'):
                raise ValueError(f'Unexpected discordant duplicate: {lab}')
            if lab in ('ALT','AST'):
                replace.X.loc[disagree,lab] = np.log1p(z[disagree]) if log else z[disagree]
                masked.X.loc[disagree,lab] = np.nan
                changed |= disagree
    if set(checks) != {'ALB','HGB','RBC','FIB','ALT','AST','CREA','UREA','UA','GLU'} or any(checks[k]['n_disagree']!=1 for k in ('ALT','AST')):
        raise ValueError('Duplicate audit differs from the documented cohort (10 duplicates; one ALT and one AST disagreement)')
    masks={}; extremes={}
    for lab in ('GGT','FIB'):
        x,_=numeric(raw[specs[lab][0]]); x=x.mask(x<0).to_numpy(float)
        maxval=float(np.nanmax(x)); m=np.isfinite(x)&(x==maxval)
        expected={'GGT':1642.,'FIB':25.3}[lab]
        if not np.isclose(maxval,expected,rtol=0,atol=1e-8): raise ValueError(f'{lab} maximum differs from documented value: {maxval}')
        masks[lab]=m; extremes[lab]=dict(raw_maximum=maxval,n_at_max=int(m.sum()),n_nonsevere=int((m&(cohort.y==0)).sum()),n_severe=int((m&(cohort.y==1)).sum()))
    union=masks['GGT']|masks['FIB']
    def info(m):
        return dict(n_affected_patients=int(m.sum()),nonsevere=int((m&(cohort.y==0)).sum()),severe=int((m&(cohort.y==1)).sum()))
    variants=[('reference_first_columns',cohort,dict(n_affected_patients=0,n_changed_cells=0)),
              ('replace_discordant_ALT_AST',replace,dict(**info(changed),n_changed_cells=2)),
              ('mask_discordant_ALT_AST',masked,dict(**info(changed),n_changed_cells=2))]
    for name,m in [('exclude_GGT_max_patient',masks['GGT']),('exclude_FIB_max_patient',masks['FIB']),('exclude_both_max_patients',union)]:
        variants.append((name,cohort.subset(np.flatnonzero(~m)),dict(**info(m),n_excluded_patients=int(m.sum()))))
    return variants,dict(duplicate_columns=checks,discordant_patients=info(changed),extreme_values=extremes,extreme_patient_overlap=int((masks['GGT']&masks['FIB']).sum()))


def dq_reference(workbook_hash, cohort, inference_path, characterization_path):
    a=json.loads(inference_path.read_text(encoding='utf-8')); c=json.loads(characterization_path.read_text(encoding='utf-8'))
    for d,status in [(a,'PASS_DIFFERENTIAL_NETWORK_INFERENCE'),(c,'PASS_CLINICAL_CHARACTERIZATION')]:
        if d.get('status')!=status or d.get('workbook_sha256')!=workbook_hash or d.get('stage_counts')!=cohort.audit['stage_counts'] or d.get('binary_counts')!=cohort.audit['binary_counts'] or d.get('n_eligible')!=len(cohort.y):
            raise ValueError('Historical summary status, workbook SHA256 or cohort counts mismatch')
        if d.get('duplicate_lab_header_checks')!=cohort.audit['duplicate_lab_header_checks']:
            raise ValueError('Historical duplicate-header audit mismatch')
    p=a['analyses']['Pearson']
    if a.get('reduced_bootstrap_warning') or p.get('status')!='PASS' or p['bootstrap_replicates']!=9999 or p['n_edges']!=253 or p['lab_names']!=list(cohort.X.columns):
        raise ValueError('Full primary Pearson inference reference required')
    if {frozenset(r['labs']) for r in c['interaction_primary']}!={frozenset(x) for x in CC_PAIRS} or any(r['status']!='PASS' for r in c['interaction_primary']):
        raise ValueError('Full eight-pair characterization reference required')
    return a,p,c['interaction_primary']


def dq_verify_baseline(network, interactions, prior_network, prior_interactions):
    # Point estimates should reproduce even when the number of bootstrap draws changes.
    ref={frozenset(e['edge']):e for e in prior_network['edges']}
    errors=[]
    for e in network['edges']:
        old=ref[frozenset(e['edge'])]
        if e['pair_counts']!=old['pair_counts']: raise ValueError('Baseline pair counts do not reproduce historical inference')
        errors.extend(abs(e[k]-old[k]) for k in ('rho_nonsevere','rho_severe','difference'))
    rerr=max(errors)
    ref={frozenset(e['labs']):e for e in prior_interactions}; errors=[]
    for e in interactions:
        old=ref[frozenset(e['labs'])]
        if e['status']!='PASS' or e['n']!=old['n'] or e['n_severe']!=old['n_severe']: raise ValueError('Baseline regression status or sample size mismatch')
        errors.extend(abs(e['effect'][k]-old['effect'][k]) for k in ('beta','OR','se'))
        errors.extend(abs(e[k]-old[k]) for k in ('p_lrt','p_holm'))
    ierr=max(errors)
    if rerr>1e-8 or ierr>1e-5: raise ValueError(f'Historical baseline mismatch: correlation error={rerr}, regression error={ierr}')
    return dict(max_absolute_correlation_error=float(rerr),max_absolute_interaction_error=float(ierr),verified=True)


def dq_compact(network, interactions):
    keys={frozenset(x) for x in CC_PAIRS}
    # All 253 edges remain in maxT; retain only candidate/significant rows in this report.
    return dict(n=network['n'],class_counts=network['class_counts'],n_edges=network['n_edges'],bootstrap_replicates=network['bootstrap_replicates'],bootstrap_attempts=network['bootstrap_attempts'],global_test=network['global_test'],modules=network['modules'],n_edges_fwer=network['n_edges_fwer'],n_modules_holm=network['n_modules_holm'],selected_edges=[{k:e[k] for k in ('edge','rho_nonsevere','rho_severe','difference','pair_counts','bootstrap_se','ci95_simultaneous_maxT','p','p_fwer_maxT')} for e in network['edges'] if frozenset(e['edge']) in keys or e['p_fwer_maxT']<=.05],interactions=interactions)


def dq_main():
    import hashlib
    from data import find_workbook
    p=argparse.ArgumentParser(description='Data Quality Sensitivity Analysis: discordant duplicates and extreme laboratory values')
    p.add_argument('--file',type=Path); p.add_argument('--sheet',default='导出筛选结果'); p.add_argument('--confirm-one-row-per-patient',action='store_true')
    p.add_argument('--inference-reference',type=Path,default=Path('experiment_inference_summary.json'))
    p.add_argument('--characterization-reference',type=Path,default=Path('experiment_characterization_summary.json'))
    p.add_argument('--output',type=Path,default=Path(DQ_OUTPUT)); p.add_argument('--bootstrap',type=int,default=1999); p.add_argument('--threads',type=int,default=1)
    args=p.parse_args()
    if not args.confirm_one_row_per_patient: p.error('Confirm one row per patient')
    if args.bootstrap<199 or args.threads<1: p.error('At least 199 resamples and positive thread count required; <1999 is a smoke test only')
    if args.output.name!=DQ_OUTPUT or args.output.resolve() in {args.inference_reference.resolve(),args.characterization_reference.resolve()}: p.error(f'Use --output PATH/{DQ_OUTPUT}; historical files must not be overwritten')
    report=dict(experiment='Data Quality Sensitivity Analysis',settings=dict(bootstrap=args.bootstrap,reduced_bootstrap_warning=args.bootstrap<1999,alpha=.05,candidate_pairs=CC_PAIRS,interaction_scale='original pair-complete mean and SD held fixed across scenarios',network='existing di_analyze Pearson; all 253 edges, 15 cross-domain tests; preprocessing refit per scenario',multiplicity='maxT across 253 edges; Holm across 15 cross-domain comparisons and 8 interactions separately per scenario'),notes=['Sensitivity scenarios are diagnostic, not corrections to source records. No clinical adjudication or measurement timing verification. Duplicate replacement changes only discordant overlapping cells; missing primary values are not filled. Exclusion removes the entire patient row for all ties at each recorded maximum, with union for joint exclusion.', 'The original full-run references remain the main analysis. A new same-budget baseline and identical bootstrap seed across scenarios facilitate comparison; P values may differ from the historical 9999-draw reference because of Monte Carlo variation. No inference across sensitivity scenarios or independent validation.', 'All eight candidate interactions are refit with the original scale and complete relevant observations; the same family is retained for Holm correction. No classifier refitting, no patient identifiers or patient-level exports. No conclusion about clinical correctness of extreme values or duplicate columns.'],analyses={})
    try:
        workbook=Path(args.file or find_workbook()); digest=hashlib.sha256(workbook.read_bytes()).hexdigest()
        cohort=load_cohort(workbook,args.sheet,True)
        report.update(workbook_sha256=digest,n_eligible=len(cohort.y),stage_counts=cohort.audit['stage_counts'],binary_counts=cohort.audit['binary_counts'],measurement_timing_verified=cohort.audit['measurement_timing_verified'],versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__))
        a,prior,prior_inter=dq_reference(digest,cohort,args.inference_reference,args.characterization_reference)
        variants,checks=dq_variants(cohort,workbook,args.sheet); report['data_quality_audit']=checks
        seed=int(a['seed'])+17001; report['settings']['bootstrap_seed']=seed
        report['historical_primary']=dq_compact(prior,prior_inter)
        scales={pair:cc_scale(cohort,pair) for pair in CC_PAIRS}
        with threadpool_limits(limits=args.threads):
            for name,variant,changes in variants:
                print(f'{name}: n={len(variant.y)}; running {args.bootstrap} bootstrap replicates...',flush=True)
                try:
                    net=di_analyze(variant,'Pearson',args.bootstrap,seed)
                    if net['n_edges']!=253 or net['dropped_labs'] or len(net['modules'])!=15: raise ValueError('Edge family changed; no comparable maxT inference')
                    inter=[cc_models(variant,pair,scale=scales[pair]) for pair in CC_PAIRS]; cc_adjust(inter)
                    if name=='reference_first_columns': report['baseline_reproduction']=dq_verify_baseline(net,inter,prior,prior_inter)
                    result=dq_compact(net,inter); result.update(status='PASS' if all(r['status']=='PASS' for r in inter) else 'PARTIAL',changes=changes)
                    report['analyses'][name]=result
                    print(f"  global P={net['global_test']['p']:.4g}; maxT edges={net['n_edges_fwer']}; Holm interactions={sum(r['p_holm'] is not None and r['p_holm']<=.05 for r in inter)}",flush=True)
                except Exception as exc:
                    report['analyses'][name]=dict(status='FAIL',changes=changes,blocker=f'{type(exc).__name__}: {exc}')
                    if name=='reference_first_columns': raise
        report['status']='PASS_DATA_QUALITY_SENSITIVITY' if all(r['status']=='PASS' for r in report['analyses'].values()) else 'PARTIAL_DATA_QUALITY_SENSITIVITY'
    except Exception as exc: report.update(status='FAIL_DATA_QUALITY_SENSITIVITY',blocker=f'{type(exc).__name__}: {exc}')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(report['status'],report.get('blocker',''),'| Summary:',args.output.resolve(),flush=True)
    if report['status']!='PASS_DATA_QUALITY_SENSITIVITY': raise SystemExit(2)


if __name__=='__main__':
    import sys
    if '--screening' in sys.argv:
        sys.argv.remove('--screening'); screening_main()
    elif '--tuning' in sys.argv:
        sys.argv.remove('--tuning'); main()
    elif '--fusion' in sys.argv:
        sys.argv.remove('--fusion'); fusion_main()
    elif '--network' in sys.argv:
        sys.argv.remove('--network'); ng_main()
    elif '--tabpfn' in sys.argv:
        sys.argv.remove('--tabpfn'); tp_main()
    elif '--correlation' in sys.argv:
        sys.argv.remove('--correlation'); dc_main()
    elif '--multiclassifier' in sys.argv:
        sys.argv.remove('--multiclassifier'); mc_main()
    elif '--inference' in sys.argv:
        sys.argv.remove('--inference'); di_main()
    elif '--biomarker' in sys.argv:
        sys.argv.remove('--biomarker'); bm_main()
    elif '--characterization' in sys.argv:
        sys.argv.remove('--characterization'); cc_main()
    elif '--data-quality' in sys.argv:
        sys.argv.remove('--data-quality'); dq_main()
    else:
        dq_main()
