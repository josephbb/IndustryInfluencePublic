import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.models import get_binary_probability
import os
def simple_subplot_error_bars(plot_data_sorted, fig, ax):
    sns.set_style("white")
    sns.set_context("paper", font_scale=1.2)
    y_positions = range(len(plot_data_sorted))
    colors = sns.color_palette("colorblind", len(plot_data_sorted))

    for i, (_, row) in enumerate(plot_data_sorted.iterrows()):
        ax.errorbar(
            row["mean_pct"],
            i,
            xerr=[
                [row["mean_pct"] - row["low_pct"]],
                [row["high_pct"] - row["mean_pct"]],
            ],
            fmt="o",
            capsize=0,
            color=colors[i],
            markersize=8,
            linewidth=2,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(plot_data_sorted["y"])
    ax.set_xlabel("Percent of Corpus", fontsize=12)
    ax.set_ylabel("")

    ax.set_xlim(0, 100)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()


def plot_disclosure_norms_model(
    idata,
    years,
    *,
    ax=None,
    credible_levels=(50, 75, 89, 95),
):
    years = np.asarray(years)
    if ax is None:
        ax = plt.gca()

    logit_p = idata.posterior["logit_p"]
    ax.plot(
        years,
        logit_p.mean(dim=["chain", "draw"]),
        color="darkred",
    )
    for cr in credible_levels:
        low = np.percentile(logit_p, (100 - cr) / 2, axis=(0, 1))
        high = np.percentile(logit_p, 100 - (100 - cr) / 2, axis=(0, 1))
        ax.fill_between(
            years,
            low,
            high,
            alpha=0.1,
            label=f"{cr}% credible interval",
            color="darkred",
            edgecolor=None,
            linewidth=0,
            zorder=-1,
        )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Disclosure Probability")
    ax.set_xlabel("Publication Year")
    ax.set_xlim(years.min(), years.max())
    return ax


def competing_timeseries(df_competing, coverage_2025=12 / 10, ax=None):
    df_competing["publication_year"] = df_competing['publication_year_x']
    years = sorted(df_competing["publication_year"].unique())
    fin = df_competing.groupby(["publication_year"])["Employment_CI"].sum().reindex(years).astype(float).values
    fund = df_competing.groupby(["publication_year"])["Funding_CI"].sum().reindex(years).astype(float).values
    collab = df_competing.groupby(["publication_year"])["Collaboration_CI"].sum().reindex(years).astype(float).values

    total_yearly = np.concatenate([fin, fund, collab]).astype(float)

    year_coverage = np.ones(len(years))
    year_coverage[-1] = coverage_2025
    year_coverage = np.concatenate([year_coverage, year_coverage, year_coverage])

    type_labels = (
        ["Employment"] * len(years)
        + ["Funding"] * len(years)
        + ["Collaboration"] * len(years)
    )
    year_labels = years * 3

    timeseries_data = pd.DataFrame(
        {
            "total_yearly": total_yearly,
            "type": type_labels,
            "year": year_labels,
            "coverage": year_coverage,
        }
    )

    til_2024 = timeseries_data[timeseries_data["year"] <= 2024]

    sns.lineplot(data=til_2024, x="year", y="total_yearly", hue="type", marker="o")

    ts_24_25 = timeseries_data[timeseries_data["year"] >= 2024].copy()

    ts_24_25.loc[ts_24_25["year"] == 2025, "total_yearly"] *= 12 / 10

    sns.lineplot(
        data=ts_24_25,
        x="year",
        y="total_yearly",
        hue="type",
        marker="o",
        linestyle="--",
        legend=False,
    ax=ax,
    )


    any_di = df_competing.groupby(["publication_year"])["Any"].sum().reindex(years).astype(float).to_numpy(copy=True)
    any_di[-1] *= 12 / 10
    ax.plot(years[:-1], any_di[:-1], color="darkblue", linestyle="-", label="Any DI", marker="o")
    ax.plot(
        years[-2:],
        any_di[-2:],
        color="darkblue",
        linestyle="--",
        marker="o",
    )

    total_published = df_competing.groupby(["publication_year"]).size().reindex(years).astype(float).to_numpy(copy=True)
    total_published[-1] *= 12/10

    ax.plot(years[-2:], total_published[-2:], color="gray", linestyle=":", marker="o")
    ax.plot(
        years[:-1],
        total_published[:-1],
        color="gray",
        linestyle="-",
        label='Total Publications',
        marker="o",
        
    )
    
    ax.set_xticks([2010,2015, 2020, 2025])
    ax.set_ylabel("Total Papers")
    ax.set_xlabel("")

    ax.legend(loc="upper left")
    ax.legend(title="",  loc="upper left")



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

def simple_subplot_error_bars(plot_data_sorted, ax):
    sns.set_style("white")
    sns.set_context("paper", font_scale=1.2)
    y_positions = range(len(plot_data_sorted))
    colors = sns.color_palette("colorblind", len(plot_data_sorted))

    for i, (_, row) in enumerate(plot_data_sorted.iterrows()):
        ax.errorbar(
            row["mean_pct"],
            i,
            xerr=[
                [row["mean_pct"] - row["low_pct"]],
                [row["high_pct"] - row["mean_pct"]],
            ],
            fmt="o",
            capsize=0,
            color=colors[i],
            markersize=8,
            linewidth=2,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(plot_data_sorted["y"])
    ax.set_xlabel("Percent of Corpus", fontsize=12)
    ax.set_ylabel("")

    ax.set_xlim(0, 100)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def plot_lorenz_curve(data):
    data = np.sort(data) 
    n = len(data)
    sns.set_style('white')
    cumulative_population = np.arange(1, n + 1) / n
    cumulative_income = np.cumsum(data) / np.sum(data)

    cumulative_population = np.insert(cumulative_population, 0, 0)
    cumulative_income = np.insert(cumulative_income, 0, 0)

    plt.plot(cumulative_population, cumulative_income, label="Lorenz Curve", color='blue')
    plt.plot([0, 1], [0, 1], color='k', linestyle='--', label="Line of Equality")
    plt.fill_between(cumulative_population, cumulative_income, cumulative_population, color='lightblue', alpha=0.5)
    plt.xlabel("Cumulative share of Authors")
    plt.ylabel("Cumulative share of DI")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()

def plot_DI_disclosure_vs_company_years(trace, ax, di_authors):
    plt.sca(ax)
    plt.plot(np.linspace(0, di_authors['Total_Company_Years'].max(), 100), trace.posterior['sim_p'].mean(dim=('chain', 'draw')), color='darkred')
    sns.set_style('white')

    for percentile in [50, 75, 89, 97]:
        low = np.percentile(trace.posterior['sim_mu'].values, (100 - percentile) / 2, axis=(0,1))
        high = np.percentile(trace.posterior['sim_mu'].values, 100 - (100 - percentile) / 2, axis=(0,1))
        plt.fill_between(np.linspace(0, di_authors['Total_Company_Years'].max(), 100), low, high, color='darkred', alpha=0.3, label=f'{percentile}% CI')
        


    
    plt.xlim(1, di_authors['Total_Company_Years'].max())
    plt.ylim(0,1)

    plt.xlabel('Company-Years of DI')
    plt.ylabel('Proportion Disclosed')
    plt.tight_layout()

def plot_profile_competing(author_df, trace, ax=None):
    x = author_df["in_corpus_papers"].values

    plt.plot(
        np.linspace(x.min(), x.max(), 100),
        trace.posterior["sim_mu"].mean(dim=["chain", "draw"]),
        color="darkblue",
    )
    for cr in [50, 75, 89, 95]:
        lower = np.percentile(
            trace.posterior["sim_mu"].values, (100 - cr) / 2, axis=(0, 1)
        )
        upper = np.percentile(
            trace.posterior["sim_mu"].values, 100 - (100 - cr) / 2, axis=(0, 1)
        )
        plt.fill_between(
            np.linspace(x.min(), x.max(), 100),
            lower,
            upper,
            alpha=0.1,
            label=f"{cr}% credible interval",
            color="darkblue",
            zorder=1,
        )

    ax.set_xlabel("Number of Papers in Corpus")
    ax.set_ylabel("DI Probability")

    ax.set_xlim(1, 13)
    ax.set_ylim(0, 1)
    ax.set_xticks(ticks=np.arange(1, 14, 1), labels=np.arange(1, 14, 1))


def plot_editor_author_overlap(
    idata,
    ax=None,
    colors=None,
    show=False,
    print_summary=True,
):
    posterior = idata.posterior["p"]
    data_sets = {
        "Editor": 100 * (posterior[..., 1] + posterior[..., 3]),
        "Author(s)": 100 * (posterior[..., 2] + posterior[..., 3]),
        "Editor and\nAuthor(s)": 100 * posterior[..., 3],
        "Editor or\n Author(s)": 100 * posterior[..., 1:].sum(axis=-1),
    }

    labels, means, lower_ci, upper_ci = [], [], [], []
    sns.set_context("paper", font_scale=1)
    for label, data in data_sets.items():
        arr = np.asarray(data).reshape(-1)
        labels.append(label)
        means.append(float(np.mean(arr)))
        lower_ci.append(float(np.percentile(arr, 2.5)))
        upper_ci.append(float(np.percentile(arr, 97.5)))

    if ax is None:
        fig, ax = plt.subplots(figsize=(3, 3))
    else:
        fig = ax.figure

    x_pos = np.arange(len(labels))
    errors = np.vstack(
        [
            np.array(means) - np.array(lower_ci),
            np.array(upper_ci) - np.array(means),
        ]
    )
    colors = sns.color_palette('colorblind', n_colors=len(labels))
    
    for idx, label in enumerate(labels):
        ax.errorbar(
            means[idx],
            x_pos[idx],
            xerr=[[errors[0, idx]], [errors[1, idx]]],
            fmt="o",
            capsize=0,
            capthick=2,
            markersize=8,
            linewidth=2,
            color=colors[idx % len(colors)],
        )

    ax.set_xlabel("Percent of papers")
    ax.set_yticks(x_pos)
    ax.set_yticklabels(labels, rotation=0)
    ax.grid(False)
    ax.set_xlim(0, max(upper_ci) * 1.1)
    ax.set_xlim(0, 100)
    fig.tight_layout()

    summary = pd.DataFrame(
        {
            "label": labels,
            "mean": means,
            "low": lower_ci,
            "high": upper_ci,
        }
    )

    return fig, ax, summary


def tfidf_figure(diff, top_class0, top_class1, n_top=10):
    
    top_class0 = diff.sort_values(ascending=False).head(n_top)
    top_class1 = diff.sort_values().head(n_top)

    plot_df = pd.concat([top_class0, top_class1])
    plot_df = plot_df.reset_index()
    plot_df.columns = ['word', 'tfidf_diff']
    plot_df['class'] = ['Industry' if x in top_class0.index else 'Independent' for x in plot_df['word']]

    plot_df = plot_df.sort_values(by='tfidf_diff')

    plt.figure(figsize=(4, 6))
    sns.barplot(x='tfidf_diff', y='word', hue='class', data=plot_df, dodge=False, palette=['#1f77b4', '#ff7f0e'])
    plt.axvline(0, color='gray', linestyle='--')
    plt.xlabel('Mean TF-IDF Difference')
    plt.ylabel('Word')
    plt.tight_layout()

    plt.arrow(.05, 8, dx=0, dy=-4, head_width=0.01, head_length=0.5, fc='grey', ec='grey')
    plt.text(0.035, 6, "Independent", rotation=90, va='center', ha='left', color='grey')
    plt.text(-0.055, 12, "Industry", rotation=90, va='center', ha='left', color='grey')
    plt.arrow(-.04, 10, dx=0, dy=4, head_width=0.01, head_length=0.5, fc='grey', ec='grey')
    plt.xlim(-.1, .1)


    plt.legend().remove()


def plot_community_industry_ties(community_probs_trace, paper_df, topic_labels, mappings):
    for idx in range(len(topic_labels)):
        label = topic_labels[mappings[idx]]
        mu = np.mean(community_probs_trace.posterior["p"][:,:, idx].values)
        mu2 = paper_df[paper_df['community_id']==idx]['Any'].mean()
        low, high = np.percentile(community_probs_trace.posterior["p"][:,:, idx].values, [3, 97])
        plt.scatter(mu, idx, label=f"Topic {idx} - {label}", s=100)
        plt.errorbar([mu], [idx], xerr=[[mu - low], [high - mu]], capsize=0)  
        
    topic_labels = [topic_labels[mappings[i]] for i in range(len(topic_labels))]
    plt.yticks(range(len(topic_labels)), topic_labels)

    plt.xlabel("Proportion of papers with industry ties")
    plt.xlim(0, 1)
    #vline at overall proportion of papers with industry ties
    overall_ci_proportion = paper_df['Any'].mean()
    plt.axvline(overall_ci_proportion, color='grey', linestyle='--', label='Overall CI Proportion')


def IRR_plot(plot_df, ax, pal = sns.color_palette("colorblind", n_colors=6)):
    
    plt.sca(ax)
    for i, (_, row) in enumerate(plot_df.iterrows()):
        plt.errorbar(
            x=i,  # or row["Metric"] if categorical
            y=row["IRR_Mean"],
            yerr=[[row["IRR_Mean"] - row["IRR_HDI_Lower"]], 
                [row["IRR_HDI_Upper"] - row["IRR_Mean"]]],
            fmt='o',
            markersize=8,
            color=pal[i],
            label=row["Metric"]
        )
    plt.xticks(ticks=range(len(plot_df)), labels=['Almetrics\nScore', 'News', 'Citations', 'Policy', 'Social \nMedia', 'Wikipedia'])
    plt.ylim(0,5)
    #log scale y axis
    plt.plot([ -1, 6], [1, 1], 'k--', lw=1)
    #rotate x axis labels
    plt.xticks(rotation=45, ha='center')
    plt.xlim(-0.5, len(plot_df)-0.5)
    plt.ylabel("Relative Impact")