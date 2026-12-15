from typing import Optional, Dict, Any
import numpy as np
import pymc as pm
import arviz as az
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from bertopic.dimensionality import BaseDimensionalityReduction
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def pymc_fit(
    draws: int = 2000,
    tune: int = 2000,
    chains: int = 4,
    target_accept: float = 0.95,
    random_seed: int = 42,
    cores: Optional[int] = None,
    progressbar: bool = False,
    default_sample_kwargs: Optional[Dict[str, Any]] = None,
):
    default_sample_kwargs = default_sample_kwargs or {}

    def _wrap(build_fn):
        def _runner(
            *args,
            summary_vars=None,
            coords=None,
            sample_kwargs=None,
            ppc=True,
            pbar=None,
            **kwargs,
        ):
            # Default: one worker per chain. IASIMPLE_SAMPLE_CORES overrides (the
            # synthetic pipeline sets cores=1 to avoid PyMC multiprocessing deadlocks
            # in headless runs — result-identical, just sequential).
            skw = dict(
                draws=draws,
                tune=tune,
                chains=chains,
                target_accept=target_accept,
                random_seed=random_seed,
                return_inferencedata=True,
                progressbar=progressbar if pbar is None else pbar,
                idata_kwargs={"log_likelihood": True},
                nuts_sampler="nutpie",
            )
            skw.update(default_sample_kwargs)
            if sample_kwargs:
                skw.update(sample_kwargs)

            resolved_cores = cores
            if resolved_cores is None:
                env_cores = os.environ.get("IASIMPLE_SAMPLE_CORES")
                if env_cores:
                    resolved_cores = int(env_cores)
                else:
                    resolved_cores = skw["chains"]
            skw["cores"] = resolved_cores

            with pm.Model(coords=coords) as model:
                build_fn(*args, model=model, coords=coords, **kwargs)
                idata = pm.sample(**skw)
                if ppc:
                    pm.sample_posterior_predictive(idata, extend_inferencedata=True)

            if summary_vars:
                print(az.summary(idata, var_names=summary_vars, hdi_prob=0.95))
            return idata

        return _runner

    return _wrap


@pymc_fit(progressbar=False)
def get_binary_probability(*, model=None, N: int, K: int, **_):
    """
    Beta-Binomial (conjugate) for a single binomial observation.
    """
    with model:
        theta = pm.Beta("theta", alpha=1, beta=1)
        pm.Binomial("y", n=N, p=theta, observed=K)


@pymc_fit(progressbar=False)
def run_nb_cr_model(
    df_competing,
    x_col: str,
    y_col: str,
    *,
    model=None,
    coords=None,
):
    x_raw = df_competing[x_col].to_numpy()
    y_raw = df_competing[y_col].to_numpy()

    mask = np.isfinite(x_raw) & np.isfinite(y_raw)
    x = (x_raw[mask].astype(int) > 0).astype(int)
    y = np.clip(np.rint(y_raw[mask]).astype(int), 0, None)

    mu_anchor = np.log(np.mean(y) + 1e-6)

    if coords is None:
        coords = {"obs_id": np.arange(y.size)}

    with model:
        x = pm.Data("x", x, dims="obs_id")
        y = pm.Data("y_obs", y, dims="obs_id")
        mu_anchor = pm.Data("mu_anchor", mu_anchor)
        intercept = pm.Normal("intercept", mu=mu_anchor, sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=1)
        alpha = pm.Lognormal("alpha", mu=np.log(50), sigma=0.75, shape=2)

        log_mu = intercept + beta * x
        mu = pm.Deterministic("mu", pm.math.exp(log_mu), dims="obs_id")

        pm.NegativeBinomial("y_like", mu=mu, alpha=alpha[x], observed=y, dims="obs_id")

        pm.Deterministic("mu0", pm.math.exp(intercept))
        pm.Deterministic("mu1", pm.math.exp(intercept + beta))
        pm.Deterministic("IRR", pm.math.exp(beta))
        pm.Deterministic("diff", pm.math.exp(intercept + beta) - pm.math.exp(intercept))


@pymc_fit(progressbar=False)
def run_disclosure_time_model(
    *,
    model=None,
    coords=None,
    t_c: np.ndarray,
    N: np.ndarray,
    k: np.ndarray,
):
    with model:
        alpha = pm.Normal("alpha", mu=0, sigma=1.5)
        beta = pm.Normal("beta", 0.0, 0.5)

        logit_p = pm.Deterministic("logit_p", pm.math.invlogit(alpha + beta * t_c))
        pm.Binomial("y_obs", n=N, p=logit_p, observed=k)


@pymc_fit(progressbar=False)
def author_binomial_model(
    *,
    model=None,
    coords=None,
    N: np.ndarray,
    K: np.ndarray,
    x: np.ndarray,
):

    with pm.Model() as binomial_model:
        N = pm.Data("n", N)
        K = pm.Data("k", K)
        sim_data = pm.Data("sim_data", np.linspace(x.min(), x.max(), 100))
        alpha = pm.Normal("alpha", mu=0, sigma=1)
        beta = pm.Normal("beta", mu=0, sigma=1)
        logit_p = alpha + beta * x
        p = pm.Deterministic("p", pm.math.sigmoid(logit_p))
        sim_mu = pm.Deterministic("sim_mu", pm.math.sigmoid(alpha + beta * sim_data))
        sim_p = pm.Deterministic("sim_p", pm.math.sigmoid(alpha + beta * sim_data))
        likelihood = pm.Binomial("likelihood", n=N, p=p, observed=K)
        trace = pm.sample(1000, tune=1000, return_inferencedata=True)


@pymc_fit(progressbar=False)
def nb_author_model(
    *,
    model=None,
    coords=None,
    y: np.ndarray,
):
    with pm.Model() as nbmodel_auth:
        mu = pm.HalfNormal("mu", 5)
        phi = pm.Exponential("alpha", 1.0)
        likelihood = pm.NegativeBinomial("likelihood", mu=mu, alpha=phi, observed=y)


@pymc_fit(progressbar=False)
def logistic_regression(x: np.ndarray, y: np.ndarray, *, model=None, **_):
    with pm.Model() as logistic_model:
        sim_x = pm.Data("sim_x", value=np.linspace(x.min(), x.max(), 100))
        alpha = pm.Normal("alpha", mu=0, sigma=1)
        beta = pm.Normal("beta", mu=0, sigma=1)
        mu = alpha + beta * x
        sim_mu = pm.Deterministic("sim_mu", pm.math.invlogit(alpha + beta * sim_x))
        theta = pm.Deterministic("theta", pm.math.invlogit(mu))
        y_obs = pm.Bernoulli("y_obs", p=theta, observed=y)


def calculate_gini_index(data):
    data = np.sort(data)
    n = len(data)

    ci = np.cumsum(data) / np.sum(data)
    cp = np.arange(1, n + 1) / n

    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    area_lorenz = _trapz(ci, cp)
    area_equality = 0.5

    gini_index = (area_equality - area_lorenz) / area_equality
    return gini_index


@pymc_fit(progressbar=False)
def editor_dirichlet(
    *,
    model=None,
    coords=None,
    n: int,
    counts: int,
):
    with pm.Model() as m:
        p = pm.Dirichlet("p", a=np.ones(4))
        obs = pm.Multinomial("obs", n=counts.sum(), p=p, observed=counts)


@pymc_fit(progressbar=False)
def editor_completeness_model(
    *,
    model=None,
    coords=None,
    n: int,
    counts: np.ndarray,
):
    with pm.Model() as editor_completeness_model:
        p = pm.Dirichlet("p", a=np.ones(3))
        obs = pm.Multinomial("obs", n=n, p=p, observed=counts)


@pymc_fit(progressbar=False)
def coauthor_editor_model(
    *, model=None, coords=None, N: np.ndarray, K: np.ndarray, x: np.ndarray
):
    with pm.Model() as m:
        alpha = pm.Normal("alpha", 0, 1.5)
        beta = pm.Normal("beta", 0, 1.5)
        logit_p = alpha + beta * x
        p = pm.Deterministic("p", pm.math.sigmoid(logit_p))
        K_obs = pm.Binomial("K_obs", n=N, p=p, observed=K)


@pymc_fit(progressbar=False)
def community_probs(*, model=None, coords=None, n: np.ndarray, y: np.ndarray):

    with pm.Model() as model:
        alpha = pm.Normal("alpha", 0, 1)
        beta = pm.Normal("delta", alpha, 1, shape=len(n))
        p = pm.Deterministic("p", pm.math.invlogit(beta))
        y_obs = pm.Binomial("y_obs", n=n, p=p, observed=y)


def topic_model_bert(paper_df):
    docs = paper_df["abstract"]
    y = paper_df["community_id"]
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    empty_dimensionality_model = BaseDimensionalityReduction()
    clf = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
    ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)
    custom_stopwords = list(CountVectorizer(stop_words="english").get_stop_words())
    custom_stopwords.extend(
        [
            "social",
            "media",
            "abstract",
        ]
    )

    vectorizer_model = CountVectorizer(stop_words=custom_stopwords, ngram_range=(1, 3))

    topic_model = BERTopic(
        umap_model=empty_dimensionality_model,
        hdbscan_model=clf,
        ctfidf_model=ctfidf_model,
        embedding_model=embedding_model,
        vectorizer_model=vectorizer_model,
        verbose=True,
        calculate_probabilities=False,  
    )

    topics, probs = topic_model.fit_transform(docs, y=y)

    print("\n Topic Results:")
    topic_info = topic_model.get_topic_info()
    print(topic_info[["Topic", "Count", "Name", "Representation"]])

    return topics, probs, topic_info, topic_model
