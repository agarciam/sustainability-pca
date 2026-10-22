# -*- coding: utf-8 -*-
"""
Title:  Socioeconomic Capacity and Water-Service Performance Across Mexican 
        States by High-Dimensional Principal Component Analysis~(PCA)
        
Author: Andrés García-Medina
email: andgarm.n@gmail.com
"""


"""
###############################################################################
### Settings
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
import os

path=os.getcwd()

"""
### Names and abbreviations:
    `INDICATORS` connects every original CSV column with its descriptive name 
    and the short label used in the graph. `STATE_ABBR` contains the full names
    and plot abbreviations of all federal entities.
"""

COUNTRY = {"name": "Mexico", "abbreviation": "MX"}

INDICATORS = {
    "pib_2020_per_capita_pesos_constantes_2018": {
        "name": "GDP per capita",
        "abbreviation": "GDP",
    },
    "unidades_economicas_2018_por_10000_hab_2020": {
    "name": "Private-sector establishments per 10,000 inhabitants",
    "abbreviation": "Establishments",
    },

    "personal_ocupado_2018_por_10000_hab_2020": {
    "name": "Private-sector employed personnel per 10,000 inhabitants",
    "abbreviation": "Employment",
    },

    "cobertura_agua_red_publica_pct": {
        "name": "Public-network water coverage",
        "abbreviation": "Water",
    },
    "cobertura_drenaje_pct": {
        "name": "Drainage coverage",
        "abbreviation": "Drainage",
    },
    "caudal_tratado_2018_lps_por_10000_hab_2020": {
        "name": "Treated wastewater flow per 10,000 inhabitants",
        "abbreviation": "Treatment",
    },
    "escolaridad_promedio_15_mas": {
        "name": "Mean years of schooling (population aged 15+)",
        "abbreviation": "Schooling",
    },
    "formalidad_laboral_2020_pct": {
        "name": "Formal employment",
        "abbreviation": "Formality",
    },

    "suficiencia_ingreso_laboral_pct": {
        "name": "Labor income adequacy",
        "abbreviation": "Adequacy",
    },

    "inversion_publica_estatal_2020_pesos_per_capita": {
        "name": "State public investment per capita",
        "abbreviation": "Investment",
    },
}

STATE_ABBR = {
    "Aguascalientes": "AGS",
    "Baja California": "BC",
    "Baja California Sur": "BCS",
    "Campeche": "CAM",
    "Coahuila de Zaragoza": "COA",
    "Colima": "COL",
    "Chiapas": "CHIS",
    "Chihuahua": "CHIH",
    "Ciudad de México": "CDMX",
    "Durango": "DGO",
    "Guanajuato": "GTO",
    "Guerrero": "GRO",
    "Hidalgo": "HGO",
    "Jalisco": "JAL",
    "México": "MEX",
    "Michoacán de Ocampo": "MICH",
    "Morelos": "MOR",
    "Nayarit": "NAY",
    "Nuevo León": "NL",
    "Oaxaca": "OAX",
    "Puebla": "PUE",
    "Querétaro": "QRO",
    "Quintana Roo": "QROO",
    "San Luis Potosí": "SLP",
    "Sinaloa": "SIN",
    "Sonora": "SON",
    "Tabasco": "TAB",
    "Tamaulipas": "TAM",
    "Tlaxcala": "TLAX",
    "Veracruz de Ignacio de la Llave": "VER",
    "Yucatán": "YUC",
    "Zacatecas": "ZAC",
}

indicator_key = pd.DataFrame(
    [{"column": column, **metadata} for column, metadata in INDICATORS.items()]
)

state_key = pd.DataFrame(
    {"state": list(STATE_ABBR),
     "state_abbreviation": list(STATE_ABBR.values()),
     "country": COUNTRY["name"],
     "country_abbreviation": COUNTRY["abbreviation"],
    }
)

"""
###############################################################################
### Data:
    The first CSV column contains the federal-entity names
"""

data = pd.read_csv(path+"/data/data.csv",index_col=0)

data.index = data.index.map(STATE_ABBR)

data = data.rename(
    columns={
        key: value["abbreviation"]
        for key, value in INDICATORS.items()
    }
)


summary = data.describe().T[
    ["mean", "std", "min", "50%", "max"]
].rename(
    columns={
        "mean": "Mean",
        "std": "SD",
        "min": "Min.",
        "50%": "Median",
        "max": "Max.",
    }
)

summary.index = [
    "GDP",
    "Establishments",
    "Employment",
    "Water",
    "Drainage",
    "Treatment",
    "Schooling",
    "Formality",
    "Adequacy",
    "Investment",
]

summary.to_latex(
    path+"/files/descriptive_statistics.txt",
    float_format="%.2f",
    caption="Descriptive statistics of the indicators included in the PCA.",
    label="tab:descriptive_statistics",
    escape=True,
)

summary.to_csv(path+"/files/descriptive_statistics.csv", float_format="%.2f")



"""
###############################################################################
### Standardize the indicators and plot a heatmap
"""

X = data
standardized = (X - X.mean()) / X.std(ddof=1)
S = standardized.cov()
eigval, eigvec = np.linalg.eig(S)


"""
## Heatmap of correlation matrix
"""

fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(
    S,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    annot=True,
    fmt=".2f",
    linewidths=0.5,
    linecolor="white",
    cbar_kws={
        "label": "Correlation",
        "shrink": 0.8
    },
    annot_kws={"fontsize": 9},
    ax=ax
)


plt.savefig(
    path+"/figures/correlation_matrix.png",
    dpi=600,
    bbox_inches="tight"
)



"""
## Pairplot of variables
"""
sns.set_theme(style="white", context="paper")

g = sns.pairplot(
    data,
    diag_kind="hist",
    corner=True,
    plot_kws={
        "s": 35,
        "alpha": 0.8,
        "edgecolor": "white",
        "linewidth": 0.4,
    },
    diag_kws={
        "bins": 8,
        "alpha": 0.8,
    }
)

g.fig.set_size_inches(11, 11)

for ax in g.axes.flatten():
    if ax is not None:
        ax.tick_params(labelsize=8)

g.fig.tight_layout()


plt.savefig(
    path+"/figures/pairplot_indicators.png",
    dpi=600,
    bbox_inches="tight"
)


"""
##############################################################################
## fit PCA
"""

pca = PCA(svd_solver="full")
scores = pca.fit_transform(standardized)
explained_ratio = pca.explained_variance_ratio_

# Eigenvalues of the correlation matrix, normalized to sum to p.
n_variables = standardized.shape[1]
eigenvalues = n_variables * explained_ratio


# sklearn stores components as rows
component_weights = pca.components_.T.copy()

correlation_loadings = component_weights * np.sqrt(eigenvalues)

"""
### Explained variance and loading heatmaps:
    Proportion of variance explained by each principal component
    and cumulative proportion of variance explained.
"""


fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Individual proportion of variance explained
ax = axes[0]
ticks = np.arange(pca.n_components_) + 1
ax.plot(ticks, explained_ratio, marker="o")
ax.set_xlabel("Principal Component")
ax.set_ylabel("Proportion of Variance Explained")
ax.set_ylim(0, 1)
ax.set_xticks(ticks)

# Cumulative proportion of variance explained
ax = axes[1]
ax.plot(ticks, explained_ratio.cumsum(), marker="o")
ax.set_xlabel("Principal Component")
ax.set_ylabel("Cumulative Proportion of Variance Explained")
ax.set_ylim(0, 1)
ax.set_xticks(ticks)

fig.tight_layout()

plt.savefig(
    path+"/figures/pca_explained_variance.png",
    dpi=600,
    bbox_inches="tight"
)


"""
###############################################################################
### Marchenko-Pastur upper bound
"""


n, p = standardized.shape
q = p / n

# Marchenko-Pastur support
mp_lower = (1 - np.sqrt(q))**2
mp_upper = (1 + np.sqrt(q))**2

# Grid over the MP support
lambda_grid = np.linspace(mp_lower, mp_upper, 1000)

# Marchenko-Pastur density
mp_density = (
    np.sqrt((mp_upper - lambda_grid) * (lambda_grid - mp_lower))
    / (2 * np.pi * q * lambda_grid)
)


# Components whose eigenvalues exceed the MP upper edge
mp_selected = np.where(eigenvalues > mp_upper)[0] + 1

print(f"n = {n}")
print(f"p = {p}")
print(f"q = p/n = {q:.4f}")
print(f"Marchenko-Pastur upper bound = {mp_upper:.4f}")
print(f"Components above the MP bound: {mp_selected.tolist()}")


# Plot

fig, ax = plt.subplots(1, 2, figsize=(12, 4))

# Theoretical Marchenko-Pastur distribution
ax[0].plot(
    lambda_grid,
    mp_density,
    linewidth=2,
    label="MP density"
)

ax[0].fill_between(
    lambda_grid,
    mp_density,
    alpha=0.20
)

# MP upper edge
ax[0].axvline(
    mp_upper,
    color="red",
    linestyle="--",
    linewidth=1,
    label=rf"$\lambda_+ = {mp_upper:.2f}$"
)

# Empirical PCA eigenvalues shown along the x-axis
ax[0].scatter(
    eigenvalues,
    np.zeros_like(eigenvalues),
    marker="|",
    s=150,
    label="PCA eigenvalues"
)

ax[0].set_xlabel("Eigenvalue")
ax[0].set_ylabel(r"$\rho(\lambda)$")
ax[0].legend()


# Visual comparison with the empirical eigenvalues

ax[1].plot(
    ticks,
    eigenvalues,
    marker="o",
    label="PCA eigenvalues"
)

ax[1].axhline(
    mp_upper,
    color="red",
    linestyle="--",
    label=rf"$\lambda_+ = {mp_upper:.2f}$"
)

ax[1].set_xlabel("Principal Component")
ax[1].set_ylabel("Eigenvalue")
ax[1].set_xticks(ticks)
ax[1].legend()

plt.grid()
plt.tight_layout()
plt.savefig(
    path+"/figures/pca_marchenko_pastur.png",
    dpi=600,
    bbox_inches="tight"
)



"""
###############################################################################
# Compare the two quantities used to interpret the PCA:
#   component weights V and correlation loadings V * sqrt(lambda).
#   Only PC1 and PC2 are shown because these are the components used in the 
    biplots.
"""

pcs = ["PC1", "PC2"]

weights_df = pd.DataFrame(
    component_weights[:, :2],
    index=data.columns,
    columns=pcs
)

correlation_df = pd.DataFrame(
    correlation_loadings[:, :2],
    index=data.columns,
    columns=pcs
)

fig, axes = plt.subplots(1, 2, figsize=(10, 6))

# Component weights
sns.heatmap(
    weights_df,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    cbar=False,
    ax=axes[0]
)
axes[0].set_title("Component weights")
axes[0].set_xlabel("")
axes[0].set_ylabel("")

# Correlation loadings: corr(variable, PC)
sns.heatmap(
    correlation_df,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    cbar_kws={"label": "Loading"},
    ax=axes[1]
)
axes[1].set_title("Correlation loadings")
axes[1].set_xlabel("")
axes[1].set_ylabel("")

fig.tight_layout()

plt.savefig(
    path+"/figures/pca_loading_heatmaps.png",
    dpi=600,
    bbox_inches="tight"
)



"""
###############################################################################
###  Biplot using component weights
"""

# Principal components to display
i, j = 0, 1

fig, ax = plt.subplots(figsize=(8, 8))

# State scores
ax.scatter(scores[:, i], scores[:, j], s=25, alpha=0.7)

for k, state in enumerate(data.index):
    ax.text(
        scores[k, i],
        scores[k, j],
        state,
        fontsize=8,
        ha="left",
        va="bottom"
    )

# Component weights
for k, variable in enumerate(data.columns):
    x = component_weights[k, i]
    y = component_weights[k, j]

    ax.arrow(
        0, 0, x, y,
        color="crimson",
        alpha=0.75,
        width=0.008,
        head_width=0.08,
        length_includes_head=True
    )

    ax.text(
        x, y, variable,
        color="crimson",
        fontsize=9
    )

# Reference lines and labels
ax.axhline(0, color="0.8", lw=0.8)
ax.axvline(0, color="0.8", lw=0.8)


ax.set_xlabel(f"PC{i+1} ({100 * explained_ratio[i]:.1f}% of variance)")
ax.set_ylabel(f"PC{j+1} ({100 * explained_ratio[j]:.1f}% of variance)")
ax.set_title("Biplot using component weights")

plt.grid()
plt.savefig(
    path+"/figures/biplot_component_loadings.png",
    dpi=600,
    bbox_inches="tight"
)



"""
###############################################################################
### Correlation biplot:
    Correlation biplot following the correlation-loading interpretation
    of Cadima & Jolliffe (1995) and Jolliffe (2002).

    Main change relative to the original biplot:
    component weights:      V
    correlation loadings:   L = V * sqrt(lambda)

    To keep the same biplot logic, the observation scores are rescaled as
    T* = T / sqrt(lambda)
    so that the approximate PCA reconstruction is preserved:
    X ≈ T* @ L.T
"""

# Principal components to display
i, j = 0, 1

# Standardized PC scores for the correlation biplot
correlation_scores = scores / np.sqrt(eigenvalues)

fig, ax = plt.subplots(figsize=(8, 8))

# State scores
ax.scatter(
    correlation_scores[:, i],
    correlation_scores[:, j],
    s=25,
    alpha=0.7
)

for k, state in enumerate(data.index):
    ax.text(
        correlation_scores[k, i],
        correlation_scores[k, j],
        state,
        fontsize=8,
        ha="left",
        va="bottom"
    )

# Correlation loadings: each arrow coordinate is corr(variable, PC)
for k, variable in enumerate(data.columns):
    x = 2*correlation_loadings[k, i]
    y = 2*correlation_loadings[k, j]

    ax.arrow(
        0, 0, x, y,
        color="crimson",
        alpha=0.75,
        width=0.008,
        head_width=0.08,
        length_includes_head=True
    )

    ax.text(
        x, y, variable,
        color="crimson",
        fontsize=9
    )

# Reference lines and labels
ax.axhline(0, color="0.8", lw=0.8)
ax.axvline(0, color="0.8", lw=0.8)

ax.set_xlabel(
    f"PC{i+1} ({100 * explained_ratio[i]:.1f}% of variance)"
)
ax.set_ylabel(
    f"PC{j+1} ({100 * explained_ratio[j]:.1f}% of variance)"
)

ax.set_title("Correlation biplot")

plt.grid()
plt.savefig(
    path+"/figures/biplot_correlation_loadings_jolliffe.png",
    dpi=600,
    bbox_inches="tight"
)



"""
###############################################################################
### Linear regression
"""
formula = (
    "Water ~ Schooling + Adequacy"
)

modelo = smf.ols(formula, data=data).fit()

print(modelo.summary())


# Coefficient table
ci = modelo.conf_int(alpha=0.05)

table = pd.DataFrame({
    "Variable": modelo.params.index,
    "Coefficient": modelo.params.values,
    "Std. error": modelo.bse.values,
    "t": modelo.tvalues.values,
    "p": modelo.pvalues.values,
    "95% CI lower": ci.iloc[:, 0].values,
    "95% CI upper": ci.iloc[:, 1].values,
})

# Display very small p-values without rounding them to zero.
table["p"] = table["p"].map(
    lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"
)

table.to_latex(
    path+"/files/regression_summary.txt",
    index=False,
    escape=True,
    float_format="%.3f",
    column_format="lrrrrrr",
    caption=(
        "Multiple linear regression results "
        "with Water as the dependent variable."
    ),
    label="tab:regresion_water",
    position="htbp"
)




"""
###############################################################################
### Regression Diagnosis
"""


# Diagnostics for the fitted model
fitted = np.asarray(modelo.fittedvalues)
residuals = np.asarray(modelo.resid)
influence = modelo.get_influence()

standardized_residuals = influence.resid_studentized_internal
cooks_distance = influence.cooks_distance[0]

# Labels of the observations used in the fit
labels = np.asarray(modelo.model.data.row_labels).astype(str)
n = len(residuals)

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# 1. Residuals versus fitted values
ax = axes[0, 0]
ax.scatter(fitted, residuals, alpha=0.8)
smoothed = lowess(residuals, fitted, frac=0.7)
ax.plot(smoothed[:, 0], smoothed[:, 1], color="crimson",
        label="LOWESS trend")
ax.axhline(0, color="black", linestyle="--", linewidth=1)
ax.set(xlabel="Fitted Water", ylabel="Residual")
ax.legend()

# Label the three most extreme standardized residuals
for i in np.argsort(np.abs(standardized_residuals))[-3:]:
    ax.annotate(labels[i], (fitted[i], residuals[i]),
                xytext=(5, 5), textcoords="offset points", fontsize=9)

# 2. Q–Q plot: comparison with a normal distribution
ax = axes[0, 1]
sm.qqplot(standardized_residuals, line="45", ax=ax)
ax.set(xlabel="Theoretical normal quantiles",
       ylabel="Observed quantiles")

# 3. Scale–location plot: residual dispersion
ax = axes[1, 0]
scale = np.sqrt(np.abs(standardized_residuals))
ax.scatter(fitted, scale, alpha=0.8)
smoothed = lowess(scale, fitted, frac=0.7)
ax.plot(smoothed[:, 0], smoothed[:, 1], color="crimson")
ax.set(xlabel="Fitted Water",
       ylabel=r"$\sqrt{|\mathrm{standardized\ residual}|}$")

# 4. Cook's distance: influence on the fit
ax = axes[1, 1]
positions = np.arange(n)
ax.vlines(positions, 0, cooks_distance, color="steelblue")
ax.scatter(positions, cooks_distance, color="steelblue", s=25)
ax.axhline(4 / n, color="crimson", linestyle="--",
           label=f"Reference 4/n = {4/n:.3f}")
ax.set_xticks(positions)
ax.set_xticklabels(labels, rotation=90, fontsize=8)
ax.set(xlabel="Observation", ylabel="Cook's distance")
ax.legend()


ax.grid(alpha=0.2)

fig.tight_layout()
plt.savefig(path+"/figures/residual_diagnostics.png", dpi=300, bbox_inches="tight")
plt.show()