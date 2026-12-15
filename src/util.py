import pandas as pd
import numpy as np
from src.models import get_binary_probability, run_disclosure_time_model
import networkx as nx
import tqdm.notebook as tqdm
from networkx.algorithms import community
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
import string
import re
import arviz as az
from nltk.corpus import stopwords
nltk.download('stopwords')
nltk.download('wordnet')




def _stack_draws(idata, varname):
    arr = idata.posterior[varname]
    return arr.stack(sample=("chain", "draw")).values

def summarize_irr_from_beta(idata, hdi_prob=0.95):
    beta = _stack_draws(idata, 'beta')
    irr_mean = float(np.exp(beta).mean())
    lo_log, hi_log = az.hdi(beta, prob=hdi_prob)
    irr_lo, irr_hi = float(np.exp(lo_log)), float(np.exp(hi_log))
    return irr_mean, irr_lo, irr_hi

def summarize_diff(idata, hdi_prob=0.95):
    diff = _stack_draws(idata, "diff")
    d_mean = float(diff.mean())
    d_lo, d_hi = map(float, az.hdi(diff, prob=hdi_prob))
    return d_mean, d_lo, d_hi


rename_dict = columns = {
    "index": "Param",
    "mean": "Mean",
    "hdi_2.5%": "5\\%",
    "hdi_97.5%": "95\\%",
    "mcse_mean": "MCSE",
    "mcse_sd": "MCSE SD",
    "ess_bulk": "ESS Bulk",
    "ess_tail": "ESS Tail",
    "r_hat": "$\\hat{r}$",
}

COMPANY_NORMALIZATION = {
    "facebook": "meta",
    "meta": "meta",
    "meta platforms": "meta",
    "meta platforms, inc.": "meta",
}


def set_table(summary_df):
    summary_df.rename(columns=rename_dict, inplace=True)
    remaining_cols = len(summary_df.columns) - 1
    column_format = "l|" + "r" * remaining_cols
    return summary_df, column_format


def prepare_fig_1a_data(df_competing):
    plot_data = pd.DataFrame(
        {
            "y": ["Disclosed", "Identifiable", "Found", "Industry", "Any"],
            "N": [
                df_competing["Disclosed"].size,
                df_competing["Identifiable"].size,
                df_competing["Found"].size,
                df_competing["Industry_Coauthored"].size,
                df_competing["Any"].size,
            ],
            "K": [
                df_competing["Disclosed"].sum(),
                df_competing["Identifiable"].sum(),
                df_competing["Found"].sum(),
                df_competing["Industry_Coauthored"].sum(),
                df_competing["Any"].sum(),
            ],
        }
    )
    print(plot_data)

    posteriors = [
        get_binary_probability(N=int(row["N"]), K=int(row["K"]))
        for _, row in plot_data.iterrows()
    ]

    plot_data["low"] = [
        np.percentile(posterior.posterior["theta"].values, 2.5)
        for posterior in posteriors
    ]
    plot_data["high"] = [
        np.percentile(posterior.posterior["theta"].values, 97.5)
        for posterior in posteriors
    ]
    plot_data["mean"] = [
        np.mean(posterior.posterior["theta"].values) for posterior in posteriors
    ]

    plot_data_sorted = plot_data.sort_values("mean", ascending=True).reset_index(
        drop=True
    )

    plot_data_sorted["mean_pct"] = plot_data_sorted["mean"] * 100
    plot_data_sorted["low_pct"] = plot_data_sorted["low"] * 100
    plot_data_sorted["high_pct"] = plot_data_sorted["high"] * 100

    return plot_data_sorted, posteriors


def prepare_ci_types_data(df_competing, by_total=True):
    plot_data = pd.DataFrame(
        {
            "y": ["Funding", "Employment", "Collaboration", "Multiple"],
            "N": [
                df_competing["Funding_CI"].size,
                df_competing["Employment_CI"].size,
                df_competing["Collaboration_CI"].size,
                df_competing["Funding_CI"].size,  # Same total for "Multiple"
            ],
            "K": [
                df_competing["Funding_CI"].sum(),
                df_competing["Employment_CI"].sum(),
                df_competing["Collaboration_CI"].sum(),
                (
                    (
                        df_competing["Funding_CI"].astype("int")
                        + df_competing["Employment_CI"].astype("int")
                        + df_competing["Collaboration_CI"].astype("int")
                    )
                    > 1
                ).sum(),
            ],
        }
    )

    if by_total:
        total_any_di = df_competing["Any"].sum()
        plot_data["N"] = total_any_di

    posteriors = [
        get_binary_probability(N=row["N"], K=row["K"])
        for _, row in plot_data.iterrows()
    ]

    plot_data["low"] = [
        np.percentile(posterior.posterior["theta"].values, 2.5)
        for posterior in posteriors
    ]
    plot_data["high"] = [
        np.percentile(posterior.posterior["theta"].values, 97.5)
        for posterior in posteriors
    ]
    plot_data["mean"] = [
        np.mean(posterior.posterior["theta"].values) for posterior in posteriors
    ]

    plot_data_sorted = plot_data.sort_values("mean", ascending=True).reset_index(
        drop=True
    )

    plot_data_sorted["mean_pct"] = plot_data_sorted["mean"] * 100
    plot_data_sorted["low_pct"] = plot_data_sorted["low"] * 100
    plot_data_sorted["high_pct"] = plot_data_sorted["high"] * 100

    return plot_data_sorted, posteriors


def _publication_year_col(df: pd.DataFrame) -> str:
    if "publication_year_x" in df.columns:
        return "publication_year_x"
    return "publication_year"


def prepare_disclosure_timeseries_data(lit_df: pd.DataFrame):
    di_only = lit_df[lit_df["Any"] == 1].copy()
    year_col = _publication_year_col(di_only)

    years_full = np.arange(
        di_only[year_col].min(), di_only[year_col].max() + 1
    )

    grp = di_only.groupby(year_col)["Disclosed"]
    k = grp.sum().reindex(years_full, fill_value=0).to_numpy(dtype="int64")
    N = grp.count().reindex(years_full, fill_value=0).to_numpy(dtype="int64")

    mask = N > 0
    years_full = years_full[mask]
    k, N = k[mask], N[mask]

    t = np.arange(len(years_full), dtype="float64")
    t_c = t - t.mean()

    return t_c, N, k, years_full


def competing_timeseries(lit_df):
    t_c, N, k, _ = prepare_disclosure_timeseries_data(lit_df)
    return run_disclosure_time_model(t_c=t_c, N=N, k=k)


def summarize_disclosure_trend(idata, hdi_prob: float = 0.95) -> dict:
    beta = idata.posterior["beta"].values
    return {
        "Beta_mean": float(np.mean(beta)),
        "BetaLow": float(np.percentile(beta, 2.5)),
        "BetaHigh": float(np.percentile(beta, 97.5)),
    }


def save_disclosure_trend_artifacts(
    idata,
    table_path=None,
    *,
    years=None,
    figure_name: str = "Norms_model.png",
    hdi_prob: float = 0.95,
):
    from src.latex import artifacts_path, save_latex_table, save_results

    path = table_path or artifacts_path("tables", "logistic_paper_trend_model_params.tex")
    temp = az.summary(
        idata, var_names=["alpha", "beta"], round_to=2, hdi_prob=hdi_prob
    ).reset_index()
    temp, column_format = set_table(temp)
    save_latex_table(
        temp,
        path,
        column_format=column_format,
        float_format="%.2f",
    )
    save_results(summarize_disclosure_trend(idata, hdi_prob=hdi_prob), namespace="DisclosureTrend")
    if years is not None:
        from src.figures import plot_disclosure_norms_model
        from src.latex import save_figure
        import matplotlib.pyplot as plt

        plot_disclosure_norms_model(idata, years)
        save_figure(figure_name, dpi=300)
        plt.close()
    return temp


def summarize_author_disclosure_prob(idata, hdi_prob: float = 0.95) -> dict:
    return summarize_disclosure_trend(idata, hdi_prob=hdi_prob)


def save_author_disclosure_prob_artifacts(
    idata,
    table_path=None,
    *,
    hdi_prob: float = 0.95,
):
    from src.latex import artifacts_path, save_latex_table, save_results

    path = table_path or artifacts_path("tables", "author_disclosure_prob_model.tex")
    temp = az.summary(
        idata, var_names=["alpha", "beta"], hdi_prob=hdi_prob, round_to=2
    ).reset_index()
    temp, column_format = set_table(temp)
    save_latex_table(
        temp,
        path,
        column_format=column_format,
        float_format="%.2f",
        escape=False,
    )
    save_results(
        summarize_author_disclosure_prob(idata, hdi_prob=hdi_prob),
        namespace="AuthorDisclosureProb",
    )
    return temp


def summarize_author_prolific_prob(idata, hdi_prob: float = 0.95) -> dict:
    beta = idata.posterior["beta"].values
    return {
        "BetaMean": round(float(np.mean(beta)), 2),
        "BetaLow": round(float(np.percentile(beta, 2.5)), 2),
        "BetaHigh": round(float(np.percentile(beta, 97.5)), 2),
    }


def save_author_prolific_prob_artifacts(
    idata,
    table_path=None,
    *,
    hdi_prob: float = 0.95,
):
    from src.latex import artifacts_path, save_latex_table, save_results

    path = table_path or artifacts_path("tables", "Author_Prolific_prob.tex")
    temp = az.summary(
        idata, var_names=["alpha", "beta"], hdi_prob=hdi_prob, round_to=2
    ).reset_index()
    temp, column_format = set_table(temp)
    save_latex_table(
        temp,
        path,
        column_format=column_format,
        float_format="%.2f",
        escape=False,
    )
    save_results(
        summarize_author_prolific_prob(idata, hdi_prob=hdi_prob),
        namespace="AuthorProlificprob",
    )
    return temp


PAPER_IMPACT_METRICS = [
    "Altmetric Attention Score",
    "News mentions",
    "Number of Dimensions citations",
    "Policy mentions",
    "Social media mentions",
    "Wikipedia mentions",
]

PAPER_IMPACT_RENAME = {
    "Altmetric Attention Score": "Attention",
    "News mentions": "News",
    "Number of Dimensions citations": "Citations",
    "Policy mentions": "Policy",
    "Social media mentions": "Social Media",
    "Wikipedia mentions": "Wikipedia",
}


def prepare_paper_impact_table(
    df: pd.DataFrame,
    *,
    group_col: str = "Any",
    row_labels: list[str] | None = None,
    label_col: str = "DI",
    agg: str = "mean",
) -> pd.DataFrame:
    grouped = df.groupby([group_col])[PAPER_IMPACT_METRICS].agg(agg).reset_index()
    if row_labels is not None:
        grouped[label_col] = row_labels
    grouped = grouped.drop(columns=group_col)
    ordered_cols = [label_col] + [c for c in grouped.columns if c != label_col]
    return grouped[ordered_cols].rename(columns=PAPER_IMPACT_RENAME)


COMMUNITY_TOPIC_LABELS = ["Misinfo Sharing", "Network Dynamics"]


def prepare_community_paper_impact_table(
    df: pd.DataFrame,
    *,
    topic_labels: list[str] | None = None,
    agg: str = "mean",
) -> pd.DataFrame:
    grouped = (
        df.groupby(["community_id"])[PAPER_IMPACT_METRICS].agg(agg).reset_index()
    )
    labels = topic_labels or COMMUNITY_TOPIC_LABELS
    grouped["Topic"] = labels
    grouped = grouped.drop(columns="community_id")
    ordered_cols = ["Topic"] + [c for c in grouped.columns if c != "Topic"]
    return grouped[ordered_cols].rename(columns=PAPER_IMPACT_RENAME)


def save_paper_impact_table(
    table: pd.DataFrame,
    table_path,
    *,
    float_format: str = "%.2f",
) -> pd.DataFrame:
    from src.latex import save_latex_table

    remaining_cols = len(table.columns) - 1
    column_format = "l|" + "r" * remaining_cols
    save_latex_table(
        table,
        table_path,
        column_format=column_format,
        float_format=float_format,
    )
    return table


NB_IMPACT_PARAM_LABELS = [
    "$\\beta_0$",
    "$\\beta_1$",
    "$\\alpha_0$",
    "$\\alpha_1$",
]


def save_nb_impact_table(
    idata,
    name: str,
    *,
    table_path=None,
    hdi_prob: float = 0.95,
):
    from src.latex import artifacts_path, save_latex_table

    path = table_path or artifacts_path("tables", f"idata_{name}.tex")
    temp = az.summary(
        idata,
        var_names=["intercept", "beta", "alpha"],
        hdi_prob=hdi_prob,
        round_to=2,
    ).reset_index()
    temp, column_format = set_table(temp)
    temp["Param"] = NB_IMPACT_PARAM_LABELS
    save_latex_table(
        temp,
        path,
        column_format=column_format,
        float_format="%.2f",
        escape=False,
    )
    return temp


def save_nb_impact_community_tables(
    *,
    altmetric,
    news,
    wikipedia,
    citations,
    policy,
    social,
):
    """Write NB impact parameter tables for the topical-bias / community section."""
    for idata, name in (
        (altmetric, "AltmetricModelCommunity"),
        (news, "NewsModelCommunity"),
        (wikipedia, "WikiModelCommunity"),
        (citations, "CitationsModelCommunity"),
        (policy, "PolicyModelCommunity"),
        (social, "SocialMediaModelCommunity"),
    ):
        save_nb_impact_table(idata, name)


def prepare_ci_types_authors(df_competing, by_total=False):
    plot_data = pd.DataFrame(
        {
            "y": ["Funding", "Employment", "Collaboration", "Multiple", "Any"],
            "N": [
                df_competing["Funding"].size,
                df_competing["Employment"].size,
                df_competing["Collaboration"].size,
                df_competing["Multiple"].size,
                df_competing["Any"].size,  # Same total for "Multiple"
            ],
            "K": [
                df_competing["Funding"].sum(),
                df_competing["Employment"].sum(),
                df_competing["Collaboration"].sum(),
                df_competing["Multiple"].sum(),
                df_competing["Any"].sum(),
            ],
        }
    )

    if by_total:
        total_any_di = df_competing["Any"].sum()
        plot_data["N"] = total_any_di

    posteriors = [
        get_binary_probability(N=row["N"], K=row["K"])
        for _, row in plot_data.iterrows()
    ]

    plot_data["low"] = [
        np.percentile(posterior.posterior["theta"].values, 2.5)
        for posterior in posteriors
    ]
    plot_data["high"] = [
        np.percentile(posterior.posterior["theta"].values, 97.5)
        for posterior in posteriors
    ]
    plot_data["mean"] = [
        np.mean(posterior.posterior["theta"].values) for posterior in posteriors
    ]

    plot_data_sorted = plot_data.sort_values("mean", ascending=True).reset_index(
        drop=True
    )

    plot_data_sorted["mean_pct"] = plot_data_sorted["mean"] * 100
    plot_data_sorted["low_pct"] = plot_data_sorted["low"] * 100
    plot_data_sorted["high_pct"] = plot_data_sorted["high"] * 100

    return plot_data_sorted, posteriors


def prepare_company_type_authors(df_competing, by_total=True):
    plot_data = pd.DataFrame(
        {
            "y": ["Meta", "Google", "Microsoft", "Twitter", "Multiple"],
            "N": [
                df_competing["Meta"].size,
                df_competing["Google"].size,
                df_competing["Microsoft"].size,
                df_competing["Twitter"].size,
                df_competing["Multiple"].size,
            ],
            "K": [
                df_competing["Meta"].sum(),
                df_competing["Google"].sum(),
                df_competing["Microsoft"].sum(),
                df_competing["Twitter"].sum(),
                df_competing["Multiple"].sum(),
            ],
        }
    )

    if by_total:
        total_any_di = df_competing["Any"].sum()
        plot_data["N"] = total_any_di

    posteriors = [
        get_binary_probability(N=row["N"], K=row["K"])
        for _, row in plot_data.iterrows()
    ]

    plot_data["low"] = [
        np.percentile(posterior.posterior["theta"].values, 2.5)
        for posterior in posteriors
    ]
    plot_data["high"] = [
        np.percentile(posterior.posterior["theta"].values, 97.5)
        for posterior in posteriors
    ]
    plot_data["mean"] = [
        np.mean(posterior.posterior["theta"].values) for posterior in posteriors
    ]

    plot_data_sorted = plot_data.sort_values("mean", ascending=True).reset_index(
        drop=True
    )

    plot_data_sorted["mean_pct"] = plot_data_sorted["mean"] * 100
    plot_data_sorted["low_pct"] = plot_data_sorted["low"] * 100
    plot_data_sorted["high_pct"] = plot_data_sorted["high"] * 100

    return plot_data_sorted, posteriors


def editor_completeness(EditorCV, EditorDIAuto):

    cv_isolates = (
        EditorCV[EditorCV["Type"] == "Funding"]
        .dropna(subset=["Company", "Year", "OpenAlex"])
        .assign(
            OpenAlex=lambda d: d["OpenAlex"].str.lower(),
            Company=lambda d: (
                d["Company"].str.strip().str.lower().replace(COMPANY_NORMALIZATION)
            ),
        )[["OpenAlex", "Company", "Year"]]
        .drop_duplicates()
    )

    all_di_df_isolates = (
        EditorDIAuto.dropna(subset=["Company", "Year", "OpenAlex"])
        .assign(
            OpenAlex=lambda d: d["OpenAlex"].str.split("/").str[-1].str.lower(),
            Company=lambda d: (
                d["Company"].str.strip().str.lower().replace(COMPANY_NORMALIZATION)
            ),
        )[["OpenAlex", "Company", "Year"]]
        .drop_duplicates()
    )

    cv_missing_di_by_oa = (
        cv_isolates.merge(
            all_di_df_isolates,
            on=["OpenAlex", "Company", "Year"],
            how="left",
            indicator=True,
        )
        .query("_merge == 'left_only'")
        .drop(columns="_merge")
        .sort_values(["OpenAlex", "Year", "Company"])
        .reset_index(drop=True)
    )

    N = cv_isolates.shape[0]
    k = cv_missing_di_by_oa.shape[0]

    return cv_missing_di_by_oa, k, N

def create_topic_graph(paper_df):
    G = nx.Graph()
    for idx, row in paper_df.iterrows():
        node_id = row['id_x']
        G.add_node(node_id,
                title=row['title'],
                doi=row['doi'],
                publication_year=row['publication_year'],
                journal=row['primary_location.source.display_name'],
                di = row['Any'],
                altmetrics_score= row['Altmetric Attention Score']
        )

    for idx, row in tqdm.tqdm(paper_df.iterrows(), total=paper_df.shape[0], desc="Building bibliographic coupling network"):
        node_id = row['id_x']
        references = row['referenced_works'].split('|') if pd.notna(row['referenced_works']) else []
        if len(references) > 0:
            for jdx, other_row in paper_df.iterrows():
                if idx >= jdx:
                    continue
                else:
                    other_references = other_row['referenced_works'].split('|') if pd.notna(other_row['referenced_works']) else []
                    shared_refs = set(references).intersection(set(other_references))
                    if len(shared_refs) > 0:
                        weight = len(shared_refs) / (len(references) * len(other_references))**0.5
                        G.add_edge(node_id, other_row['id_x'], weight=weight)
    G.remove_nodes_from(list(nx.isolates(G)))
    G.remove_edges_from(nx.selfloop_edges(G))
    K_truss = nx.k_truss(G, k=4)
    

    return K_truss


def build_ci_summary(literature: pd.DataFrame) -> pd.DataFrame:
    """Per-community size and industry-tie counts (synthetic or post-Louvain)."""
    rows = []
    for comm_id, group in literature.groupby("community_id"):
        n = len(group)
        k = int(group["Any"].astype(bool).sum())
        rows.append(
            {
                "community_id": int(comm_id),
                "community_size": n,
                "ci_papers": k,
                "ci_fraction": k / n if n else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("community_id").reset_index(drop=True)


def community_detect(G, paper_df, seed=42):
    communities_generator = community.louvain_communities(G, seed=42, weight='weight',resolution=1)
    communities = [list(c) for c in communities_generator]
    print(f"Detected {len(communities)} communities in K_truss")
    ci_summary = []
    for idx, community_nodes in enumerate(communities):
        community_size = len(community_nodes)
        ci_papers = 0
        for node in community_nodes:
            paper = paper_df[paper_df['id_x']==node]
            if not paper.empty and pd.notna(paper['Any'].values[0]) and paper['Any'].values[0]:
                ci_papers += 1
        ci_fraction = ci_papers / community_size if community_size > 0 else 0
        ci_summary.append({
            'community_id': idx,
            'community_size': community_size,
            'ci_papers': ci_papers,
            'ci_fraction': ci_fraction
        })
    ci_summary_df = pd.DataFrame(ci_summary)
    print(ci_summary_df.sort_values(by='ci_fraction', ascending=False).head(10))
    

    #add communities to graph
    for idx, community_nodes in enumerate(communities):
        for node in community_nodes:
            G.nodes[node]['community_id'] = idx
            #set paper_df community_id
            paper = paper_df[paper_df['id_x']==node]
            if not paper.empty:
                paper_df.loc[paper.index, 'community_id'] = idx

    return ci_summary_df, paper_df


def clean_basic(text):
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    english_stop_words = set(stopwords.words('english'))
    custom_stops = set(['abstract', 'social', 'media'])
    all_stop_words = english_stop_words.union(custom_stops)
    punctuation = string.punctuation

    if not isinstance(text, str):
        return ""
        
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', punctuation))
    
    tokens = [
        word for word in text.split() 
        if word and word not in all_stop_words and len(word) > 2
    ]
    
    lemmas = [lemmatizer.lemmatize(token) for token in tokens]
    
    return " ".join(lemmas)


def tfidf(paper_df, community_1=0, community_2=2):
    docs_class0 = paper_df[paper_df['community_id'] == community_1]['cleaned_abstract'].tolist()
    docs_class1 = paper_df[paper_df['community_id'] == community_2]['cleaned_abstract'].tolist()
    all_docs_preprocessed = docs_class0 + docs_class1

    vectorizer = TfidfVectorizer(
        stop_words=None, 
        ngram_range=(1, 3), 
        min_df=5, 
        tokenizer=lambda x: x.split(), 
        preprocessor=lambda x: x
    )

    vectorizer.fit(all_docs_preprocessed)

    tfidf0 = vectorizer.transform(docs_class0)
    tfidf1 = vectorizer.transform(docs_class1)

    features0 = pd.DataFrame(tfidf0.toarray(), columns=vectorizer.get_feature_names_out())
    features1 = pd.DataFrame(tfidf1.toarray(), columns=vectorizer.get_feature_names_out())

    mean0 = features0.mean(axis=0)
    mean1 = features1.mean(axis=0)

    diff = mean0 - mean1

    top_class0 = diff.sort_values(ascending=False).head(10)
    top_class1 = diff.sort_values().head(10)

    return top_class0, top_class1, diff 