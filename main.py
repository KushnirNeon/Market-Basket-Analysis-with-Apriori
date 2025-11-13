import matplotlib.pyplot as plt
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

try:
    import networkx as nx
    HAS_NX = True
except Exception:
    HAS_NX = False

DATA_PATH = "Groceries_dataset.csv"
MIN_SUPPORT = 0.001
MIN_CONF = 0.15

df = pd.read_csv(DATA_PATH)
df["itemDescription"] = df["itemDescription"].astype(str).str.strip().str.lower()
df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True).dt.date

transactions = (
    df.groupby(["Member_number", "Date"])["itemDescription"]
      .apply(lambda s: sorted(set(s.dropna())))
      .tolist()
)

te = TransactionEncoder()
te_arr = te.fit(transactions).transform(transactions)
X = pd.DataFrame(te_arr, columns=te.columns_).fillna(False).astype(bool)

def print_series_table(sr, n=10, title=None, fmt="{:.3f}"):
    if title:
        print(title)
    tmp = sr.head(n).round(6)
    rows = [(idx, fmt.format(val)) for idx, val in tmp.items()]
    if not rows:
        return
    col1 = max(len(r[0]) for r in rows)
    print("\n".join(f"{name.ljust(col1)}  {val}" for name, val in rows))

item_support = X.mean().sort_values(ascending=False)
print_series_table(item_support, 10, title="Top-10 items by support")

ax = item_support.head(15).plot(kind="bar", figsize=(10, 3), title="Top 15 items by support")
plt.subplots_adjust()
plt.show(block=False); plt.pause(10); plt.close()

freq = apriori(X, min_support=MIN_SUPPORT, use_colnames=True, max_len=3)

if not freq.empty:
    rules = association_rules(freq, metric="confidence", min_threshold=MIN_CONF)
    rules = rules.sort_values(["lift", "confidence", "support"], ascending=False)
else:
    rules = pd.DataFrame()

if not freq.empty:
    print("\nFrequent itemsets (top 10):")
    print(freq.sort_values("support", ascending=False).head(10).to_string(index=False))

if not rules.empty:
    s2txt = lambda s: ", ".join(sorted(list(s)))
    rules_show = rules.copy()
    rules_show["antecedents"] = rules_show["antecedents"].apply(s2txt)
    rules_show["consequents"] = rules_show["consequents"].apply(s2txt)

    print("\nTop rules (by lift):")
    print(
        rules_show[["antecedents", "consequents", "support", "confidence", "lift"]]
        .head(10)
        .to_string(index=False)
    )

    print("\nInterpretation examples:")
    for _, r in rules.head(3).iterrows():
        print(f"- Якщо купують [{s2txt(r['antecedents'])}], то ймовірно візьмуть "
              f"[{s2txt(r['consequents'])}] "
              f"(support={r['support']:.3f}, conf={r['confidence']:.2f}, lift={r['lift']:.2f}).")

    lift = rules["lift"]
    sizes = 80 + 220 * (lift - lift.min()) / (lift.max() - lift.min() + 1e-9)
    plt.figure(figsize=(6, 5))
    plt.scatter(rules["support"], rules["confidence"], s=sizes, alpha=0.6, edgecolors="k")
    plt.xlabel("Support"); plt.ylabel("Confidence")
    plt.title("Rules: Support vs Confidence (size ~ Lift)")
    plt.subplots_adjust()
    plt.show(block=False); plt.pause(10); plt.close()

    if HAS_NX:
        top_rules = rules.head(20)
        G = nx.DiGraph()
        for _, r in top_rules.iterrows():
            a = s2txt(r["antecedents"]); c = s2txt(r["consequents"])
            G.add_node(a); G.add_node(c); G.add_edge(a, c, weight=float(r["lift"]))
        pos = nx.spring_layout(G, k=0.8, seed=42)
        plt.figure(figsize=(10, 7))
        nx.draw(G, pos, with_labels=True, node_size=1000, node_color="#A7C7E7",
                arrows=True, font_size=8)
        plt.title("Association Rules Network (top 20 by lift)")
        plt.subplots_adjust()
        plt.show(block=False); plt.pause(10); plt.close()
