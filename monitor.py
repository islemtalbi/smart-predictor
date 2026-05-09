import pandas as pd

# Données de référence
ref_df = pd.read_csv("reference_data.csv")

# Données de production - avec les bons noms de colonnes
cols = ["satisfaction", "last_evaluation", "projects", "monthly_hours", 
        "tenure", "work_accident", "promoted_last_5years", "salary_level", "churn_proba"]
prod_df = pd.read_csv("logs/current_data.csv", names=cols, skiprows=1)
prod_df = prod_df.drop(columns=["churn_proba"], errors="ignore")

# Convertir en numérique
for col in prod_df.columns:
    prod_df[col] = pd.to_numeric(prod_df[col], errors="coerce")

print("=== RAPPORT DE MONITORING ===\n")
print(f"{'Colonne':<25} {'Moyenne Ref':>12} {'Moyenne Prod':>13} {'Drift?':>8}")
print("-" * 62)

for col in ref_df.columns:
    if col in prod_df.columns:
        mean_ref  = ref_df[col].mean()
        mean_prod = prod_df[col].mean()
        diff = abs(mean_ref - mean_prod)
        drift = "DRIFT!" if diff > 0.2 * abs(mean_ref + 0.0001) else "OK"
        print(f"{col:<25} {mean_ref:>12.3f} {mean_prod:>13.3f} {drift:>8}")

print("\nRapport termine !")