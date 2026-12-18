"""Interface web : prédire les tags d'une question Stack Overflow, ou d'un fichier de questions.

L'interface ne charge aucun modèle : elle appelle l'API FastAPI (variable d'environnement API_URL).
Lancer :  uvicorn app.api:app        puis, dans un autre terminal :  streamlit run streamlit_app.py
"""
import io

import altair as alt
import pandas as pd
import streamlit as st

from app.client import ApiClient, ApiError

BLUE, BLUE_LIGHT = "#2a78d6", "#9ec5f4"   # palette des notebooks (text_utils) : tag retenu / non retenu
MUTED = "#8c8c8c"                         # texte et seuil : lisible sur thème clair comme sombre
LABELS = {"tfidf": "TF-IDF complet", "tfidf_75": "TF-IDF 75 %", "tfidf_50": "TF-IDF 50 %",
          "tfidf_25": "TF-IDF 25 %", "distilbert": "DistilBERT"}
METRICS = [   # (clé renvoyée par l'API, libellé, explication)
    ("precision@1", "Précision@1", "Part des questions dont le tag le plus probable est un vrai tag."),
    ("micro_f1", "Micro-F1", "F1 calculé sur toutes les paires (question, tag) : pèse surtout les tags fréquents."),
    ("macro_f1", "Macro-F1", "Moyenne des F1 de chaque tag : un tag rare compte autant qu'un tag fréquent."),
    ("samples_f1", "F1 / question", "F1 calculé question par question, puis moyenné."),
]
EXAMPLES = [
    "Segmentation fault when using malloc in a loop",
    "How to bind a ListBox to an ObservableCollection in XAML?",
    "Rails migration fails with undefined method",
    "How do I parse JSON in Python?",
]

st.set_page_config(page_title="Tags Stack Overflow", page_icon="🏷️", layout="wide")


@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient()


@st.cache_data(ttl=60, show_spinner=False)
def get_models() -> list[dict]:
    return get_client().models()


def score_chart(pred: dict, threshold: float) -> alt.LayerChart:
    """Barres horizontales des top-k probabilités, ligne pointillée au seuil de décision du modèle."""
    df = pd.DataFrame(pred["top"])
    df["retenu"] = df.tag.isin(pred["tags"])
    df["label"] = [f"✓ {t}" if r else t for t, r in zip(df.tag, df.retenu)]
    # Ordre explicite (probabilité décroissante, comme renvoyé par l'API) : avec sort=None,
    # la fusion des domaines entre les couches du graphique mélange l'ordre des barres.
    y = alt.Y("label:N", sort=df.label.tolist(), title=None, axis=alt.Axis(ticks=False, domain=False, labelFontSize=13))
    x = alt.X("score:Q", title="probabilité", scale=alt.Scale(domain=[0, 1.12]),
              axis=alt.Axis(values=[0, 0.25, 0.5, 0.75, 1], format=".0%"))
    tooltip = [alt.Tooltip("tag:N"), alt.Tooltip("score:Q", format=".3f"), alt.Tooltip("retenu:N", title="retenu")]
    bars = alt.Chart(df).mark_bar(cornerRadiusEnd=4, size=18).encode(
        y=y, x=x, tooltip=tooltip,
        color=alt.condition("datum.retenu", alt.value(BLUE), alt.value(BLUE_LIGHT)))
    values = alt.Chart(df).mark_text(align="left", dx=5, fontSize=12, color=MUTED).encode(
        y=y, x=x, text=alt.Text("score:Q", format=".2f"))
    seuil = pd.DataFrame({"score": [threshold], "texte": [f"seuil {threshold:.2f}"]})
    rule = alt.Chart(seuil).mark_rule(strokeDash=[4, 3], strokeWidth=1.5, color=MUTED).encode(
        x="score:Q", tooltip=[alt.Tooltip("score:Q", title="seuil de décision", format=".2f")])
    rule_label = alt.Chart(seuil).mark_text(align="left", dx=4, dy=-6, fontSize=11, color=MUTED).encode(
        x="score:Q", y=alt.value(0), text="texte:N")
    return (bars + values + rule + rule_label).properties(height=34 * len(df) + 20)


def pct(v: float) -> str:
    return f"{100 * v:.1f} %".replace(".", ",")


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def label_of(name: str) -> str:
    return LABELS.get(name, name)


def model_caption(m: dict) -> str:
    trained = f"entraîné sur {thousands(m['n_train'])} questions · " if m.get("n_train") else ""
    return f"{trained}seuil par défaut {m['threshold']:.2f}"


def show_metrics(selected: list[str], by_name: dict):
    """Carte « Performances » de la barre latérale : métriques de test du ou des modèles choisis."""
    with st.container(border=True):
        st.markdown("**:material/monitoring: Performances**")
        sizes = {by_name[m].get("n_test") for m in selected} - {None}
        n_test = f"{thousands(sizes.pop())} questions" if len(sizes) == 1 else "questions"
        st.caption(f"Jeu de test : {n_test} jamais vues à l'entraînement.")
        if sizes:
            st.caption("⚠️ Ces modèles n'ont pas été notés sur le même jeu de test : comparaison indicative.")
        metrics = {m: by_name[m].get("metrics") for m in selected}
        if not all(metrics.values()):
            st.caption("Métriques indisponibles sur ce serveur.")
            return
        if len(selected) == 1:
            m = selected[0]
            # Écart avec le modèle par défaut, s'ils ont été notés sur les mêmes questions
            base = by_name[default]
            comparable = m != default and base.get("metrics") and base.get("n_test") == by_name[m].get("n_test")
            ref = base["metrics"] if comparable else None
            cols = st.columns(2)
            for i, (key, label, help_) in enumerate(METRICS):
                delta = None
                if ref:
                    d = 100 * (metrics[m][key] - ref[key])
                    delta = f"{d:+.1f} pt".replace(".", ",")
                    help_ += f" Écart avec {label_of(default)} en points."
                cols[i % 2].metric(label, pct(metrics[m][key]), delta, help=help_)
        else:
            table = pd.DataFrame({label_of(m): [metrics[m][k] for k, _, _ in METRICS] for m in selected},
                                 index=[label for _, label, _ in METRICS])
            st.dataframe(table.style.format(pct).highlight_max(axis=1, props="font-weight: 700"),
                         width="stretch")
            st.caption("En gras : le meilleur modèle pour chaque métrique.")


def show_prediction(pred: dict, model: dict):
    st.markdown(f"#### {label_of(model['name'])}")
    threshold = pred.get("threshold", model["threshold"])   # seuil réellement utilisé par l'API
    if abs(threshold - model["threshold"]) > 1e-9:
        st.caption(f"Seuil modifié : {threshold:.2f} (par défaut {model['threshold']:.2f})")
    st.markdown("**Tags prédits :** " + "  ".join(f"`{t}`" for t in pred["tags"]))
    st.altair_chart(score_chart(pred, threshold), width="stretch")
    with st.expander("Voir les valeurs"):
        st.dataframe(pd.DataFrame(pred["top"]).assign(retenu=lambda d: d.tag.isin(pred["tags"])),
                     hide_index=True, width="stretch")


# ---------------------------------------------------------------------------------- page
st.title("🏷️ Prédiction de tags Stack Overflow")
st.caption("À partir du titre d'une question, le modèle propose ses tags parmi les 50 plus fréquents de Stack Overflow.")

try:
    # Sur Render (plan gratuit), l'API s'endort après 15 min sans requête : le réveil prend ~1 min
    with st.spinner("Connexion à l'API… (jusqu'à une minute si elle était en veille)"):
        models = get_models()
except ApiError as e:
    st.error(str(e))
    st.stop()
by_name = {m["name"]: m for m in models}
default = next(m["name"] for m in models if m["default"])

with st.sidebar:
    st.subheader(":material/tune: Réglages")
    choices = list(by_name) + (["compare"] if len(by_name) > 1 else [])
    if len(choices) > 1:
        choice = st.radio("Modèle", choices, index=choices.index(default),
                          format_func=lambda n: "Comparer" if n == "compare" else label_of(n),
                          captions=[model_caption(by_name[n]) if n in by_name else "plusieurs modèles côte à côte"
                                    for n in choices])
    else:
        choice = choices[0]
        st.markdown(f"**Modèle :** {label_of(choice)} · {model_caption(by_name[choice])}")
        st.caption("C'est le seul modèle chargé par ce serveur d'API.")
    top_k = st.slider("Tags affichés", 1, 10, 5, help="Nombre de tags les plus probables montrés dans le graphique.")
    selected = [choice]
    if choice == "compare":
        smallest = min(by_name, key=lambda n: by_name[n].get("n_train") or float("inf"))
        pair = [default, smallest if smallest != default else next(n for n in by_name if n != default)]
        selected = st.multiselect("Modèles à comparer", list(by_name), default=pair, format_func=label_of)
        if not selected:
            st.info("Choisis au moins un modèle.")
            st.stop()

    # Seuil de décision (cut-off) : part de celui de chaque modèle, réglable de 0 à 1
    thresholds = {}   # seulement les seuils modifiés ; sinon l'API applique celui du modèle
    for m in selected:
        base = round(by_name[m]["threshold"], 2)
        value = st.slider(f"Seuil (cut-off) · {label_of(m)}" if len(selected) > 1 else "Seuil (cut-off)",
                          0.0, 1.0, base, 0.01, key=f"seuil_{m}",
                          help=f"Un tag est retenu si sa probabilité est ≥ au seuil. Par défaut : {base:.2f}, "
                               "la valeur qui donne le meilleur micro-F1, choisie sans toucher au jeu de test.")
        if value != base:
            thresholds[m] = value
    st.caption("Plus bas : plus de tags, mais plus d'erreurs. Plus haut : moins de tags, mais plus d'oublis.")

    show_metrics(selected, by_name)
    if thresholds:
        st.caption("Les performances ci-dessus sont mesurées au seuil par défaut du modèle "
                   "(la Précision@1, elle, ne dépend pas du seuil).")

    st.badge("API connectée", icon=":material/check_circle:", color="green")
    st.caption(f"`{get_client().base_url}`")
    st.caption("✓ = tag retenu (probabilité ≥ seuil du modèle ; le plus probable est toujours retenu).")
tab_one, tab_file = st.tabs(["Une question", "Un fichier de questions"])

with tab_one:
    with st.form("one"):
        title = st.text_input("Titre de la question", placeholder=EXAMPLES[0], max_chars=300)
        example = st.selectbox("…ou un exemple", [""] + EXAMPLES, format_func=lambda s: s or "—")
        submitted = st.form_submit_button("Prédire les tags", type="primary")
    question = (title or example).strip()
    if submitted and not question:
        st.warning("Écris un titre ou choisis un exemple.")
    elif submitted:
        try:
            preds = {m: get_client().predict(question, m, top_k, thresholds.get(m)) for m in selected}
        except ApiError as e:
            st.error(str(e))
        else:
            st.markdown(f"> {question}")
            for i in range(0, len(selected), 2):   # deux modèles par ligne : les graphiques restent lisibles
                for col, m in zip(st.columns(min(2, len(selected))), selected[i:i + 2]):
                    with col:
                        show_prediction(preds[m], by_name[m])

with tab_file:
    st.markdown("Un **CSV** avec une colonne `title` (les autres colonnes sont conservées), "
                "ou un **.txt** avec un titre par ligne. 5 000 questions maximum.")
    upload = st.file_uploader("Fichier", type=["csv", "txt"])
    batch_model = st.selectbox("Modèle", list(by_name), index=list(by_name).index(default),
                               format_func=label_of, key="batch_model")
    if upload is not None and st.button("Prédire les tags du fichier", type="primary"):
        try:
            with st.spinner("Prédiction en cours…"):
                result = get_client().predict_batch_csv(upload.name, upload.getvalue(), batch_model, top_k,
                                                        thresholds.get(batch_model))
        except ApiError as e:
            st.error(str(e))
        else:
            df = pd.read_csv(io.BytesIO(result), dtype=str, keep_default_na=False)
            used = thresholds.get(batch_model, by_name[batch_model]["threshold"])
            st.success(f"{len(df)} questions traitées avec {label_of(batch_model)} "
                       f"(seuil {used:.2f}).")
            st.dataframe(df, hide_index=True, width="stretch")
            st.download_button("Télécharger le CSV", result, file_name="predictions.csv", mime="text/csv")
