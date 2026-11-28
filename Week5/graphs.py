
import matplotlib.pyplot as plt

# Four usage scenarios
scenarios = [
    "Normal Usage",
    "Double Requests",
    "More Input Tokens",
    "Reduced Output Tokens"
]

# Estimated daily costs in USD
daily_costs = [1.44, 2.88, 2.22, 0.96]

# Total daily tokens
daily_tokens = [3000000, 6000000, 5600000, 2600000]

# GRAPH 1: Daily Cost Comparison
plt.figure(figsize=(10, 5))

bars = plt.bar(scenarios, daily_costs)

plt.title("Daily LLM Cost Comparison")
plt.xlabel("Usage Scenarios")
plt.ylabel("Daily Cost (USD)")
plt.xticks(rotation=15)

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"${bar.get_height():.2f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("daily_cost_comparison.png")
plt.show()


# GRAPH 2: Daily Token Usage Comparison
plt.figure(figsize=(10, 5))

bars = plt.bar(scenarios, daily_tokens)

plt.title("Daily Token Usage Comparison")
plt.xlabel("Usage Scenarios")
plt.ylabel("Total Tokens Per Day")
plt.xticks(rotation=15)

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{bar.get_height() / 1000000:.1f}M",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig("daily_token_comparison.png")
plt.show()

print("Both graphs generated successfully!")
