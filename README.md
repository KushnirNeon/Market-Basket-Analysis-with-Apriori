# Market Basket Analysis with Apriori

This Python script performs **association rule mining** on a grocery transactions dataset using the **Apriori algorithm**. It identifies frequent itemsets and generates association rules, visualizing the results with bar charts and scatter plots.

---

## Features

- Loads transaction data from CSV (`Groceries_dataset.csv`).  
- Cleans and preprocesses item descriptions and dates.  
- Aggregates transactions by customer and day.  
- Computes **frequent itemsets** with `mlxtend.apriori`.  
- Generates **association rules** (`support`, `confidence`, `lift`).  
- Visualizes:
  - Top items by support (bar chart)
  - Rules (scatter plot: support vs confidence, size ~ lift)
  - Optional rules network graph with `networkx` (top 20 rules by lift)
- Prints interpretable examples of rules.
