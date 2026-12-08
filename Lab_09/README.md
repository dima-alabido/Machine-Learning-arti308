# Lab 9 - Decision Trees and Random Forests

- `Lab09_Trees_Forests.ipynb` - the full lab: Part 1 (Kyphosis, from the lecture notebook) and Part 2 (the Task). All cells run, with outputs and observations.
- `Lab09_Task_RandomForest.ipynb` - only the Task (LendingClub loan data, Random Forest Project), the notebook to submit.
- `data/` - `kyphosis.csv` (lab) and `loan_data.csv` (task).

Run: keep the notebook next to the `data` folder, then run all cells.

Results (70/30 split):
- Lab: Decision Tree and Random Forest both give [[18, 2], [4, 1]], accuracy 0.76 (same as the lecture output; `random_state=223`).
- Task: Decision Tree accuracy 0.72 (class 1 recall 0.24), Random Forest (600 trees) accuracy 0.85 (class 1 recall 0.03). `random_state=101`, test set 2874 rows (2431 / 443), as in the expected output.
- The data is imbalanced (84% fully paid), so the Random Forest accuracy is high but it finds almost no not-fully-paid loans.

Note: the expected outputs came from runs without a seed, so the numbers here are close but not identical for the task.
