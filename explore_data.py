from tickets_data import make_tickets

df = make_tickets()

print("Dataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nLabel counts:")
print(df["label"].value_counts())

print("\nLabel percentages:")
print(df["label"].value_counts(normalize=True) * 100)

print("\nMissing values:")
print(df.isna().sum())

print("\nSample messages by category:")
for label in df["label"].unique():
    print(f"\n--- {label} ---")
    messages = df.loc[df["label"] == label, "text"]
    for message in messages.sample(12, random_state=42):
        print(message)
