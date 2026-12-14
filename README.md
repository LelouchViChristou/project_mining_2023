# Data Mining and Learning Algorithms: COVID-19 project (2023)

Course project for *Data Mining and Learning Algorithms*, Department of Computer Engineering and Informatics, University of Patras, spring 2022-2023. The assignment (in Greek) is `data_mining_project_2023.pdf`; the full write-up is `Report/report.pdf`.

Dataset: daily COVID-19 statistics for 104 countries, 01/2020 to 02/2021 ([Kaggle](https://www.kaggle.com/datasets/sambelkacem/covid19-algeria-and-world-dataset)), in `Code/data.csv`.

| Part | Script | Task |
|---|---|---|
| 1 | `Code/question1.py` | Exploratory analysis, summary statistics and correlations |
| 2 | `Code/question2.py` | Clustering countries by how well they handled the pandemic (positivity, mortality, cases per capita) |
| 3 | `Code/question3_RNN.py`, `Code/question3_SVM.py` | Forecasting Greece's test positivity rate 3 days ahead with an RNN and an SVM regressor, and comparing them |

`Code/Extras - Different Tested Approaches/` holds alternative versions that were tried and compared in the report.

## Setup

```bash
conda env create -f environment.yml
```
