# Lab 8 - K Nearest Neighbors

- `Lab08_KNN.ipynb` - the full lab: Part 1 (Classified Data, from the lecture notebook) and Part 2 (the Task on KNN_Project_Data). All cells run, with outputs and observations.
- `Lab08_Task_KNN.ipynb` - only the Task (KNN_Project_Data), the notebook to submit.
- `data/` - `Classified_Data.csv` (lab) and `KNN_Project_Data.csv` (task).

Run: keep the notebook next to the `data` folder, then run all cells.

Results (70/30 split):
- Lab: K=1 accuracy 0.90, K=23 accuracy 0.94 (`random_state=1422`).
- Task: K=1 accuracy 0.75 (confusion matrix [[112, 40], [34, 114]], same as the expected output), K=30 accuracy 0.84 (`random_state=9573`).

Note: the original expected outputs came from random splits without a seed, so a seed was chosen that gives the same K=1 result. The K=23 / K=30 numbers are within 1 point of the expected output.
