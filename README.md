# Shop customer segmentation

**Which customers have similar income and spending patterns?** We used K-means to group customers by annual income and spending score, then compared five ways of updating the cluster centers. The selected reference fit has **four clusters** and a mean silhouette of **0.382110** across **1,998 customers**.

[Project report](Project_Report.pdf) · [Comparison and validation](06_Comparison.ipynb) · [Results table](Results/Optimizer_Comparison.csv)

## How to review or rerun the project

Open notebook 06 for the complete comparison. All six notebooks contain executed tables and figures. Extract the ZIP into a short folder such as `C:\Projects`. Open the project folder containing this README. Use Python 3.12 or 3.13. The project was tested on Linux with Python 3.12.16 and 3.13.5.

**Windows PowerShell**

Check that `python --version` reports 3.12 or 3.13. If you use the Windows Python launcher, you can replace `python` in the first command with `py -3.12` or `py -3.13`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
```

To refresh only the comparison using the included results, run `.\.venv\Scripts\python.exe run_all.py 06_Comparison.ipynb` after installation.

**Linux or macOS**

Use the interpreter for your installed version. For Python 3.12 run these commands.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
```

To run the comparison alone, use `.venv/bin/python run_all.py 06_Comparison.ipynb`. The command-line runner uses a noninteractive plotting backend and embeds the figures in the notebooks.

The [runner](run_all.py) launches a fresh IPython process for each notebook and recreates the three files in `Results` from the original data. Training is offline after installation. The PDF and README describe the submitted run.

In VS Code with the Python and Jupyter extensions, select the virtual environment as the kernel. Use **Run All** in notebooks 01 through 06 in order. The five training notebooks update separate entries in one shared file, so run them one at a time. Notebook 06 can also run directly using the included trials.

## Experiments

| Notebook | Centroid update | Batch | Initial learning rate | Updates per trial |
| --- | --- | ---: | ---: | ---: |
| [01](01_GD_Momentum.ipynb) | Full-batch GD with momentum | 1,998 | 0.300 | 60 |
| [02](02_SGD_Momentum.ipynb) | SGD with momentum | 1 | 0.002 | 119,880 |
| [03](03_MiniBatch_GD_Momentum.ipynb) | Mini-batch GD with momentum | 32 | 0.020 | 3,780 |
| [04](04_RMSProp_Momentum.ipynb) | RMSProp with momentum | 32 | 0.003 | 3,780 |
| [05](05_Adam.ipynb) | Adam with first-moment momentum | 32 | 0.025 | 3,780 |
| [06](06_Comparison.ipynb) | Cluster selection, silhouette calculations and comparison | — | — | — |

Each training notebook implements its update rule. The [shared training code](src/experiment.py) handles assignments, gradients, paired runs and checks. The [plotting functions](src/plots.py) render the figures inside the notebooks.

## Data and clustering

The supplied [Customers.csv](Data/Customers.csv) from [Shop Customer Data](https://www.kaggle.com/datasets/datascientistanna/customers-dataset) contains 2,000 unique customer IDs and eight columns. This is an educational dataset. A spending score is an index, not a dollar amount.

- IDs 203 and 250 have a score of zero outside the stated 1–100 range. We preserved the source and excluded these two rows from the main fit. Including them again also selected four clusters, with silhouette 0.382261.
- Both zero incomes remain because no strictly positive lower bound is specified. The two chosen features have no missing entries. We standardized both variables to keep dollar values from dominating Euclidean distance.
- Customer ID links outputs to the source. Gender, age, profession, work experience and family size are outside the study question. We left 35 missing professions unchanged. Notebook 01 includes the full audit.

**Lecture method.** The Lloyd reference assigns observations to the nearest center and updates each center to its group mean, as in slides 8–17. We used 20 k-means++ starts per candidate and random state 42. The elbow chart displays WCSS for k = 1–10. The maximum mean silhouette for k = 2–10 selects k. Notebook 06 checks that one more Lloyd update changes no assignments.

**Internal validation.** Following slides 40–42, notebook 06 works through two customers and recomputes the silhouette directly from distances. For each customer, a is the mean distance to the other members of its group and b is the smallest mean distance to another group. The score is (b − a) / max(a, b). We checked all individual reference scores and all 25 trial means against scikit-learn. Accuracy, precision, recall and F1 require external class information that this dataset does not supply.

**Optimization extension.** The five methods use gradients to minimize the same K-means loss. Loss is inertia (WCSS) divided by the number of customers. Each trial starts from fresh k-means++ centers, with matched seeds 42, 7, 21, 73 and 101. Each method processes 60 full passes. Shuffled batches retain the final partial batch. All methods use momentum 0.9 and a cosine learning-rate schedule ending at 1% of the initial rate. RMSProp uses squared-gradient decay 0.99. Adam uses its first moment for momentum, second-moment decay 0.999 and bias correction. Both adaptive methods use epsilon 1e-8.

## Results over five starts

| Method | Mean silhouette ↑ | Silhouette SD | Mean loss ↓ | Mean inertia ↓ |
| --- | ---: | ---: | ---: | ---: |
| Full-batch GD | 0.38164856 | 0.00026885 | 0.55094484 | 1,100.7878 |
| SGD | **0.38213641** | 0.00002900 | 0.55006620 | 1,099.0323 |
| Mini-batch GD | 0.38211235 | 0.00003154 | **0.55006446** | **1,099.0288** |
| RMSProp | 0.38211299 | 0.00003235 | 0.55006553 | 1,099.0309 |
| Adam | 0.38212229 | 0.00004362 | 0.55006550 | 1,099.0309 |

SGD led mini-batch GD by only 0.00002406 in mean silhouette. Mini-batch GD achieved the lowest mean loss with far fewer updates than SGD. These small gaps depend on the training settings. Equal passes give different numbers of updates. Runtime includes training and end-of-epoch loss calculations and varies by machine.

The reference groups summarize the sample. Shuffling scores across incomes 20 times at fixed k = 4 gave silhouettes from 0.377731 to 0.384913, a range containing the observed value. This limits the evidence for four distinct customer types. The measurements describe the fitted sample and do not estimate performance on future customers.

## Saved results

- [Optimizer_Comparison.csv](Results/Optimizer_Comparison.csv) contains the means, sample deviations, training times and settings.
- [Customer_Segments.csv](Results/Customer_Segments.csv) retains all 2,000 IDs, inclusion status, reference assignments, a, b, closest competing group, silhouette and five optimizer assignments at the prespecified seed 42. The excluded rows have blank assignments. For readability, cluster IDs are aligned to the reference centers after training.
- [Trials.json](Results/Trials.json) contains the settings, centers, counts, metrics and losses for epochs 0–60 for all 25 trials. Notebook 06 reads this file to verify the results and draw the curves.

## References

- Course lecture, *Unsupervised Learning (Clustering)*, slides 8–17 and 40–42.
- [MIT 6.390, Clustering, section 12.2.2](https://introml.mit.edu/_static/spring24/LectureNotes/chapter_Clustering.pdf)
- [Scikit-learn clustering guide, silhouette coefficient](https://scikit-learn.org/stable/modules/clustering.html#silhouette-coefficient)
- [Kingma and Ba, Adam](https://arxiv.org/abs/1412.6980)
