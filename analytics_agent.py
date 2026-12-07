import os
from google import genai
import pandas as pd
from sklearn.datasets import load_iris


def get_iris_dataframe():
  iris = load_iris()
  df = pd.DataFrame(
      iris.data,
      columns=[
          "sepal_length_cm",
          "sepal_width_cm",
          "petal_length_cm",
          "petal_width_cm",
      ],
  )
  df["species"] = [iris.target_names[i].capitalize() for i in iris.target]
  return df


def compute_statistical_summary(
    sl, sw, pl, pw, knn_species, dt_species, knn_probs, dt_probs
):
  df = get_iris_dataframe()
  species_means = df.groupby("species").mean(numeric_only=True).round(2)

  near_boundary = 4.7 <= pl <= 5.1
  models_agree = knn_species == dt_species

  out_of_range = []
  bounds = {
      "Sepal Length": (sl, 4.3, 7.9),
      "Sepal Width": (sw, 2.0, 4.4),
      "Petal Length": (pl, 1.0, 6.9),
      "Petal Width": (pw, 0.1, 2.5),
  }
  for name, (val, low, high) in bounds.items():
    if val < low or val > high:
      out_of_range.append(f"{name} ({val} cm outside [{low}, {high}] cm)")

  return {
      "input_measurements": {
          "sepal_length_cm": sl,
          "sepal_width_cm": sw,
          "petal_length_cm": pl,
          "petal_width_cm": pw,
      },
      "knn_prediction": {"species": knn_species, "probs": knn_probs},
      "dt_prediction": {"species": dt_species, "probs": dt_probs},
      "models_agree": models_agree,
      "near_versicolor_virginica_boundary": near_boundary,
      "out_of_range_flags": out_of_range,
      "species_means_cm": species_means.to_dict(orient="index"),
  }


def fallback_analytics_report(context):
  m = context["input_measurements"]
  lines = [
      f"**Measurement Profile:** Sepal ({m['sepal_length_cm']} ×"
      f" {m['sepal_width_cm']} cm), Petal ({m['petal_length_cm']} ×"
      f" {m['petal_width_cm']} cm)."
  ]
  if context["models_agree"]:
    lines.append(
        "**Model Consensus:** Both KNN and Decision Tree predict"
        f" **{context['knn_prediction']['species']}**."
    )
  else:
    lines.append(
        "**Model Disagreement:** KNN predicts"
        f" **{context['knn_prediction']['species']}** while Decision Tree"
        f" predicts **{context['dt_prediction']['species']}**."
    )
  if context["near_versicolor_virginica_boundary"]:
    lines.append(
        "**Boundary Note:** Petal length falls near the 4.7–5.1 cm overlap"
        " zone between Versicolor and Virginica, where classification"
        " uncertainty increases."
    )
  if context["out_of_range_flags"]:
    lines.append(
        "**Data Quality Flag:** "
        + ", ".join(context["out_of_range_flags"])
        + "."
    )
  else:
    lines.append(
        "**Data Quality Check:** All four measurements fall within historical"
        " Iris dataset ranges."
    )
  return "\n\n".join(lines)


def run_analytics_agent(
    sl,
    sw,
    pl,
    pw,
    knn_species,
    dt_species,
    knn_probs,
    dt_probs,
    source_mode="Sliders",
    user_question=None,
):
  context = compute_statistical_summary(
      sl, sw, pl, pw, knn_species, dt_species, knn_probs, dt_probs
  )
  context["input_source"] = source_mode

  api_key = os.environ.get("GEMINI_API_KEY")
  if not api_key:
    return fallback_analytics_report(context)

  prompt = f"""
You are a Data Analytics AI Agent assisting with an Iris Flower Species Classification project.
Analyze the structured statistical context below and answer clearly, concisely, and analytically.
Do not invent numbers not present in the context.

Context:
{context}

Task:
{user_question if user_question else "Provide a concise analytics briefing covering: (1) feature comparison against species averages, (2) data quality/boundary risk, and (3) why KNN and Decision Tree gave their predictions."}
"""

  try:
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return response.text or fallback_analytics_report(context)
  except Exception:
    return fallback_analytics_report(context)