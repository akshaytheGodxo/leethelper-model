import pandas as pd
import random

# Load your cleaned dataset
df = pd.read_csv("cleaned_leetcode_dataset.csv")

# Clean and normalize the related_topics column
df["related_topics"] = df["related_topics"].fillna("").apply(
    lambda x: [t.strip() for t in str(x).split(",") if t.strip()]
)

# Let's assume we have a few users (later you’ll replace this with real user data)
usernames = ["user1", "user2", "user3", "user4", "user5"]

# Simulate which problems each user has solved
# (In reality, you'll fetch solved problems using LeetCode API)
user_solved = {}
for user in usernames:
    solved_count = random.randint(100, 500)
    solved_ids = random.sample(df["id"].tolist(), solved_count)
    user_solved[user] = df[df["id"].isin(solved_ids)]["title"].tolist()

# Generate per-topic training rows
rows = []

for user, solved_titles in user_solved.items():
    for topic in sorted({t for topics in df["related_topics"] for t in topics}):
        topic_df = df[df["related_topics"].apply(lambda topics: topic in topics)]
        total = len(topic_df)
        if total == 0:
            continue

        solved = len(topic_df[topic_df["title"].isin(solved_titles)])
        accuracy = solved / total * 100

        # difficulty-wise solved counts
        easy = len(
            topic_df[
                (topic_df["difficulty"] == "Easy")
                & (topic_df["title"].isin(solved_titles))
            ]
        )
        medium = len(
            topic_df[
                (topic_df["difficulty"] == "Medium")
                & (topic_df["title"].isin(solved_titles))
            ]
        )
        hard = len(
            topic_df[
                (topic_df["difficulty"] == "Hard")
                & (topic_df["title"].isin(solved_titles))
            ]
        )

        # average acceptance rate of solved problems
        if solved > 0:
            avg_accept_rate = topic_df[
                topic_df["title"].isin(solved_titles)
            ]["acceptance_rate"].astype(float).mean()
        else:
            avg_accept_rate = 0.0

        rows.append(
            {
                "user_id": user,
                "topic": topic,
                "solved_easy": easy,
                "solved_medium": medium,
                "solved_hard": hard,
                "total_problems": total,
                "solved": solved,
                "accuracy": round(accuracy, 2),
                "avg_accept_rate": round(avg_accept_rate, 2),
                "weak_topic": 1 if accuracy < 50 else 0,
            }
        )

train_df = pd.DataFrame(rows)
train_df.to_csv("train_data.csv", index=False)

print(f"✅ Training data generated: {len(train_df)} rows")
print(train_df.head(10))
