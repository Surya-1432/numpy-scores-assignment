import numpy as np

# =========================
# Task 1 — Generate and Inspect the Data
# =========================

np.random.seed(42)

scores = np.random.randint(50, 101, size=(5, 4))

print("Scores Array:\n", scores)


print("\nScore of 3rd student in 2nd subject:",
      scores[2, 1])


print("\nScores of last 2 students:\n",
      scores[-2:])


print("\nScores of first 3 students in subjects 2 and 3:\n",
      scores[:3, 1:3])


# =========================
# Task 2 — Analyze with Broadcasting
# =========================


column_mean = np.round(scores.mean(axis=0), 2)
print("\nColumn-wise mean:", column_mean)


curve = np.array([5, 3, 7, 2])
curved_scores = scores + curve


curved_scores = np.clip(curved_scores, 0, 100)

print("\nCurved Scores:\n", curved_scores)


row_max = curved_scores.max(axis=1)
print("\nBest subject score per student:", row_max)


# =========================
# Task 3 — Normalize and Identify
# =========================


row_min = curved_scores.min(axis=1, keepdims=True)
row_max = curved_scores.max(axis=1, keepdims=True)


normalized = (curved_scores - row_min) / (row_max - row_min)

print("\nNormalized Scores:\n", normalized)


max_index = np.unravel_index(np.argmax(normalized), normalized.shape)
print("\nHighest normalized value at (student_index, subject_index):",
      max_index)


above_90 = curved_scores[curved_scores > 90]
print("\nScores strictly above 90:", above_90)