from pathlib import Path
import json
import re

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# =========================================================
# 1. CONFIGURATION
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"
DATA_DIR = BASE_DIR / "data"
COMPARISON_PATH = DATA_DIR / "prompt_final_comparison.csv"
GENERATIVE_RESULTS_PATH = DATA_DIR / "generative_ai_results.csv"

st.set_page_config(
    page_title="Analyse des avis clients",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Analyse des sentiments et détection des aspects")
st.subheader("Analyse des avis clients en français")
st.write(
    "Cette application combine un modèle de classification des sentiments, "
    "une détection lexicale des aspects et une analyse optionnelle par IA générative."
)

# =========================================================
# 2. CHARGEMENT DU MODELE DE SENTIMENT
# =========================================================
@st.cache_resource
def load_sentiment_model(model_path):
    return joblib.load(model_path)

if not MODEL_PATH.exists():
    st.error(
        f"Modèle introuvable : {MODEL_PATH}\n\n"
        "Place le fichier sentiment_model.pkl dans le dossier models/."
    )
    st.stop()

try:
    sentiment_model = load_sentiment_model(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Impossible de charger le modèle : {exc}")
    st.info(
        "Vérifie que scikit-learn est compatible avec la version utilisée "
        "pour entraîner et enregistrer le modèle."
    )
    st.stop()


def predict_sentiment(review):
    """Prédit le sentiment global d'un avis."""
    return sentiment_model.predict([review])[0]


def sentiment_label(value):
    """Convertit la prédiction en libellé français."""
    label = str(value).strip().lower()
    if label in {"positive", "positif", "pos"}:
        return "Positif"
    if label in {"negative", "négatif", "negatif", "neg"}:
        return "Négatif"
    if label in {"neutral", "neutre", "neu"}:
        return "Neutre"
    return str(value)


# =========================================================
# 3. CATEGORIES ET DETECTION DES ASPECTS
# =========================================================
aspect_keywords = {
    "Service client": [
        "service client", "service clientèle", "support",
        "assistance", "personnel", "réponse", "conseiller",
        "conseillère", "accueil", "réactif", "réactivité"
    ],
    "Prix et finances": [
        "prix", "coût", "cout", "cher", "chère", "tarif",
        "remboursement", "paiement", "payer", "facture",
        "frais", "transaction", "abordable", "élevé", "élevés"
    ],
    "Qualité et performance": [
        "qualité", "performance", "fonctionnement",
        "efficace", "efficacité", "lent", "rapide",
        "fiable", "fiabilité", "défectueux", "panne"
    ],
    "Interface et expérience utilisateur": [
        "interface", "application", "navigation",
        "utilisation", "ergonomie", "écran", "site web",
        "facile", "difficile", "connexion"
    ],
    "Sécurité et protection": [
        "sécurité", "protection", "confidentialité",
        "données", "fraude", "piratage", "confidentiel"
    ],
    "Technologie et blockchain": [
        "technologie", "blockchain", "innovation",
        "numérique", "digital", "cryptomonnaie"
    ],
    "Livraison et logistique": [
        "livraison", "livrer", "colis", "commande",
        "retard", "transport", "expédition", "réception"
    ],
    "Services professionnels et juridiques": [
        "juridique", "contrat", "professionnel",
        "avocat", "conseil juridique", "document"
    ],
    "Santé et bien-être": [
        "santé", "bien-être", "médical", "médecin",
        "soin", "patient", "traitement"
    ],
    "Hôtellerie et tourisme": [
        "hôtel", "tourisme", "réservation",
        "séjour", "chambre", "voyage", "hébergement"
    ],
    "Services domestiques et énergétiques": [
        "énergie", "électricité", "ménage",
        "nettoyage", "chauffage", "eau", "gaz"
    ],
    "Organisation et communauté": [
        "organisation", "communauté", "événement",
        "association", "membre", "activité"
    ]
}


def detect_aspects(text):
    """Détecte les catégories dont au moins un mot-clé apparaît dans l'avis."""
    text = str(text).lower()
    detected = []

    for aspect, keywords in aspect_keywords.items():
        for keyword in keywords:
            pattern = r"(?<!\w)" + re.escape(keyword.lower()) + r"(?!\w)"
            if re.search(pattern, text):
                detected.append(aspect)
                break

    return detected


# =========================================================
# 4. ANALYSE D'UN AVIS
# =========================================================
st.header("1. Analyser un avis client")

review = st.text_area(
    "Saisissez un avis client :",
    placeholder=(
        "Exemple : Le service client est excellent, "
        "mais le prix est trop élevé et la livraison est lente."
    ),
    height=130
)

analyze = st.button("Analyser l'avis", type="primary")

if analyze:
    if not review.strip():
        st.warning("Veuillez saisir un avis client.")
    else:
        st.session_state["last_review"] = review.strip()

if "last_review" in st.session_state:
    current_review = st.session_state["last_review"]

    st.header("2. Résultats de l'analyse")

    try:
        prediction = predict_sentiment(current_review)
        sentiment = sentiment_label(prediction)

        st.subheader("Sentiment global")
        if sentiment == "Positif":
            st.success(f"Sentiment prédit : {sentiment} 😊")
        elif sentiment == "Négatif":
            st.error(f"Sentiment prédit : {sentiment} 😞")
        elif sentiment == "Neutre":
            st.info(f"Sentiment prédit : {sentiment} 😐")
        else:
            st.write(f"Sentiment prédit : **{sentiment}**")

        aspects = detect_aspects(current_review)
        st.subheader("Aspects détectés")

        if aspects:
            for aspect in aspects:
                st.write(f"✅ {aspect}")
        else:
            st.info("Aucun aspect détecté par la méthode lexicale.")

        st.caption(
            "La détection lexicale repose sur des mots-clés. "
            "Elle peut manquer des synonymes ou détecter un mot dans un contexte "
            "où l'aspect n'est pas réellement évalué."
        )

        export_df = pd.DataFrame([{
            "Avis": current_review,
            "Sentiment_global": sentiment,
            "Aspects_detectes": ", ".join(aspects)
        }])

        export_csv = export_df.to_csv(
            index=False,
            encoding="utf-8-sig"
        )

        st.download_button(
            label="Télécharger le résultat en CSV",
            data=export_csv,
            file_name="analyse_avis_client.csv",
            mime="text/csv"
        )

    except Exception as exc:
        st.error(f"Une erreur est survenue pendant l'analyse : {exc}")


# =========================================================
# 5. ANALYSE OPTIONNELLE PAR IA GENERATIVE (QWEN)
# =========================================================
st.divider()
st.header("3. Analyse par IA générative")

use_qwen = st.checkbox(
    "Activer l'analyse avec Qwen2.5-3B-Instruct",
    value=False,
    help=(
        "Le modèle est volumineux et son premier chargement peut prendre du temps. "
        "Il est préférable d'avoir suffisamment de mémoire vive."
    )
)

if use_qwen:
    if "last_review" not in st.session_state:
        st.info("Saisissez d'abord un avis et cliquez sur « Analyser l'avis ».")
    else:
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM

            MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

            @st.cache_resource
            def load_generator():
                tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_NAME,
                    torch_dtype="auto",
                    device_map="auto"
                )
                return tokenizer, model

            with st.spinner("Chargement du modèle Qwen..."):
                tokenizer, generator = load_generator()

            prompt_4 = """
Tu es un expert en analyse des avis clients en français.
Identifie uniquement les aspects explicitement présents dans l'avis
et attribue un sentiment à chaque aspect.

Utilise uniquement les catégories suivantes :
- Service client
- Prix et finances
- Qualité et performance
- Interface et expérience utilisateur
- Sécurité et protection
- Technologie et blockchain
- Livraison et logistique
- Services professionnels et juridiques
- Santé et bien-être
- Hôtellerie et tourisme
- Services domestiques et énergétiques
- Organisation et communauté

N'invente aucun aspect. Si un aspect n'est pas explicitement mentionné,
ne le retourne pas. Chaque aspect doit apparaître une seule fois.
Le sentiment doit être "positif", "négatif" ou "neutre".

Retourne uniquement un JSON de cette forme :
{"aspects":[{"aspect":"Livraison et logistique","sentiment":"négatif"}]}

Si aucun aspect n'est détecté, retourne :
{"aspects":[]}

Avis client :
""" + st.session_state["last_review"]

            messages = [{"role": "user", "content": prompt_4}]
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = tokenizer(
                formatted_prompt,
                return_tensors="pt"
            )
            input_device = generator.get_input_embeddings().weight.device
            inputs = {
                key: value.to(input_device)
                for key, value in inputs.items()
            }

            if st.button("Lancer l'analyse Qwen"):
                with st.spinner("Qwen analyse l'avis..."):
                    with torch.no_grad():
                        outputs = generator.generate(
                            **inputs,
                            max_new_tokens=300,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id
                        )

                    generated_tokens = outputs[0][
                        inputs["input_ids"].shape[1]:
                    ]
                    response = tokenizer.decode(
                        generated_tokens,
                        skip_special_tokens=True
                    ).strip()

                st.subheader("Réponse brute du modèle")
                st.code(response, language="json")

                try:
                    cleaned = re.sub(
                        r"```(?:json)?",
                        "",
                        response,
                        flags=re.IGNORECASE
                    ).replace("```", "").strip()

                    start = cleaned.find("{")
                    end = cleaned.rfind("}")
                    if start == -1 or end == -1:
                        raise ValueError("Aucun objet JSON trouvé.")

                    parsed = json.loads(cleaned[start:end + 1])
                    generated_aspects = parsed.get("aspects", [])

                    if not isinstance(generated_aspects, list):
                        raise ValueError("Le champ 'aspects' doit être une liste.")

                    st.subheader("Aspects et sentiments selon Qwen")
                    if not generated_aspects:
                        st.info("Qwen n'a détecté aucun aspect.")
                    else:
                        for item in generated_aspects:
                            if isinstance(item, dict):
                                st.write(
                                    f"**Aspect :** {item.get('aspect', 'Inconnu')}"
                                )
                                st.write(
                                    f"**Sentiment :** {item.get('sentiment', 'Inconnu')}"
                                )
                                st.divider()

                except (json.JSONDecodeError, ValueError, TypeError) as exc:
                    st.warning(f"Réponse JSON non exploitable : {exc}")

        except Exception as exc:
            st.error(f"Erreur pendant l'analyse avec Qwen : {exc}")


# =========================================================
# 6. COMPARAISON DES PERFORMANCES DES PROMPTS
# =========================================================
st.divider()
st.header("4. Comparaison des performances des prompts")

if COMPARISON_PATH.exists():
    try:
        comparison_df = pd.read_csv(COMPARISON_PATH)
        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        aspect_metrics = [
            col for col in ["Precision", "Recall", "F1-score"]
            if col in comparison_df.columns
        ]
        sentiment_metrics = [
            col for col in ["Accuracy", "F1_macro"]
            if col in comparison_df.columns
        ]

        if "Prompt" in comparison_df.columns and aspect_metrics:
            st.subheader("Détection des aspects")
            fig, ax = plt.subplots(figsize=(9, 4))
            comparison_df.set_index("Prompt")[aspect_metrics].plot(
                kind="bar",
                ax=ax
            )
            ax.set_ylim(0, 1)
            ax.set_ylabel("Score")
            ax.set_xlabel("")
            ax.set_title("Comparaison des prompts — aspects")
            ax.tick_params(axis="x", rotation=0)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        if "Prompt" in comparison_df.columns and sentiment_metrics:
            st.subheader("Classification du sentiment par aspect")
            fig, ax = plt.subplots(figsize=(9, 4))
            comparison_df.set_index("Prompt")[sentiment_metrics].plot(
                kind="bar",
                ax=ax
            )
            ax.set_ylim(0, 1)
            ax.set_ylabel("Score")
            ax.set_xlabel("")
            ax.set_title("Comparaison des prompts — sentiments")
            ax.tick_params(axis="x", rotation=0)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    except Exception as exc:
        st.warning(f"Impossible de lire le fichier de comparaison : {exc}")
else:
    st.info(
        "Fichier de comparaison absent. Place prompt_final_comparison.csv "
        "dans le dossier data/."
    )


# =========================================================
# 7. RESULTATS GENERES PAR L'IA
# =========================================================
st.header("5. Résultats générés par l'IA")

if GENERATIVE_RESULTS_PATH.exists():
    try:
        generative_df = pd.read_csv(GENERATIVE_RESULTS_PATH)
        st.dataframe(
            generative_df,
            use_container_width=True,
            hide_index=True
        )
    except Exception as exc:
        st.warning(f"Impossible de lire les résultats génératifs : {exc}")
else:
    st.info(
        "Fichier generative_ai_results.csv absent du dossier data/. "
        "Ajoute ce fichier pour afficher les résultats expérimentaux."
    )


# =========================================================
# 8. PIED DE PAGE
# =========================================================
st.divider()
st.caption(
    "Projet NLP et IA générative — Analyse des sentiments et détection "
    "des aspects dans les avis clients en français."
)
