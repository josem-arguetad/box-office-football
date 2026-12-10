# Box-Office Football ⚽📈
### Forecasting matchday attendance from team form with deep learning

> **Does winning fill stadiums, and what is it worth at the box office?**
> A PyTorch LSTM model that predicts how full a club's stadium will be for its next home match. It is then used as a scenario tool to estimate the ticket revenue that on-pitch form brings in for Serie A clubs.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data%20prep-150458?logo=pandas&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)

📄 **[Read the full report (PDF)](report/Box_Office_Football_Report.pdf)** · 📓 **[Open the notebook](notebooks/box_office_football.ipynb)**

*Final project for MGSC 673: Introduction to AI and Deep Learning, Master of Management Analytics, McGill University (Desautels), Fall 2026.*

---

## TL;DR

- Built a **three-branch neural network** (LSTM over the last 10 results + club embedding + match features) on **~21,000 matches** from Europe's top five leagues (2012–2026).
- On held-out seasons (2023/24 to 2025/26), the final model beats a strong "same as recent average" baseline: **RMSE −13%**, **R² 0.70 → 0.77**, **large misses down by a third**, and **34% lower error on matches where demand moved sharply**.
- Used as a scenario tool, it estimates that a **race for European qualification instead of a mid-table season is worth about €4.2M a season in extra ticket revenue** across five large Serie A clubs (Inter, AC Milan, Lazio, Fiorentina, Roma).

![Revenue at stake by club](images/revenue_at_stake.png)

---

## The business question

Clubs earn money from TV, merchandising, sponsorship and the gate. The link between form and the first three is well documented. This project looks at the last one, matchday demand, and asks:

1. Given a club's recent results, league standing, opponent and calendar, **how full will its stadium be for the next home match?**
2. **How many extra fans, and how much ticket revenue, does stronger form bring?**

Serie A is the focus because it has the most room to move. Its median fill rate is 0.64, and only 10% of its matches come close to selling out. In the Premier League and the Bundesliga more than 60% do.

| League | Matches | Median fill rate | Share near sell-out (≥95%) |
|---|---:|---:|---:|
| Serie A | 4,423 | 0.64 | 10.3% |
| Ligue 1 | 4,208 | 0.74 | 13.4% |
| La Liga | 4,433 | 0.77 | 9.4% |
| Premier League | 4,456 | 0.97 | 63.0% |
| Bundesliga | 3,578 | 0.98 | 61.1% |

## Data

**Source:** the public Transfermarkt dataset on Kaggle, [`davidcariboo/player-scores`](https://www.kaggle.com/datasets/davidcariboo/player-scores). The notebook downloads it with `kagglehub`, so the repository contains no data files. The project uses three tables: `games`, `clubs` and `competitions`.

**Key preparation steps**
- **Scope:** domestic league matches in the top five leagues, 2012/13 to 2025/26 (25,241 matches).
- **COVID exclusion:** matches from March 2020 to June 2022 (closed doors and capacity caps) are not used as prediction targets. They are kept as form history.
- **Capacity per match:** the official seat count when the club played in its current stadium (about 90% of matches). Otherwise the largest crowd ever recorded at the venue, so that stadium moves and rebuilds are handled.
- **Target:** fill rate = attendance ÷ capacity, between 0 and 1.
- **No leakage:** every feature is computed from information known *before kick-off*.
- **Chronological split:** train 2012/13–2019/20, validation 2022/23, test 2023/24–2025/26.

**Features**
| Group | What it captures |
|---|---|
| Form sequence | Home team's last 10 league matches (points, goals for/against, home/away), as a 10 × 5 sequence |
| League standing | Points per game, goal difference, normalized position and gap to 4th place, for both teams |
| Habit | Club's average fill rate over its previous 5 home matches |
| Opponent drawing power | The visiting club's average effect on home attendance (added in experiment E3) |
| Context | League, day of week, month, weekend flag, learned club identity |

## Model

```mermaid
flowchart TD
    A["Last 10 matches<br/>(10 steps × 5 features)"] --> L["LSTM<br/>32 hidden units"]
    B["Club ID"] --> E["Embedding<br/>8 dimensions"]
    C["Match features<br/>(36, scaled + one-hot)"] --> K
    L --> K["Concatenate"]
    E --> K
    K --> D["Dense 64 · ReLU · Dropout 0.2"]
    D --> O["Linear output:<br/>predicted change vs habit"]
    O --> P["Predicted fill rate =<br/>recent average + predicted change"]
```

| Decision | Choice |
|---|---|
| Target | Deviation from the club's recent fill rate, linear output (residual framing) |
| Loss | Mean squared error (Huber tested in E6) |
| Optimizer | Adam, lr 0.001, weight decay 1e-5, batch size 64 |
| Training | Up to 100 epochs, early stopping (patience 10) on validation loss |
| Size | About 11,000 parameters for about 14,000 training matches |

**Baselines:** a naive rule ("next crowd = average of the last five home matches") and a linear regression on all features.

## Experiments

Each experiment answers a weakness found in the error analysis. A change was adopted only if it cut validation MAE by more than 0.0005 (about 1%).

| # | Experiment | Outcome |
|---|---|---|
| E0 | Base LSTM, sigmoid output | Lower RMSE than naive but higher MAE; the sigmoid can't reach 1.0, so sell-outs were under-predicted |
| **E1** | **Predict deviation from habit (residual target)** | ✅ MAE 0.0615 → 0.0569, below the naive rule for the first time |
| E2 | Ablations (no LSTM / no club embedding) | Diagnostic: similar typical accuracy; the LSTM's value shows on unusual matches |
| **E3** | **Add opponent drawing power** | ✅ MAE → 0.0532 (−6.5%); large-move MAE −12% |
| E4 | Shorter sequences (5, 3 matches) | Slightly worse; 10 matches kept |
| E5 | Hyperparameter tuning | No gain; E3 configuration kept |
| E6 | Huber loss | Very small change; not adopted |
| E7 | 4 random seeds | MAE 0.0528 ± 0.0005, so the improvements are robust |

![Experiment summary](images/experiment_summary.png)

## Results (held-out test seasons, 5,239 matches)

| Measure | Naive rule | Final model |
|---|---:|---:|
| MAE (fill rate) | 0.0504 | **0.0476** (−5.6%) |
| RMSE | 0.0833 | **0.0725** (−13%) |
| R² | 0.70 | **0.77** |
| Matches missed by >15 pts | 7.5% | **5.1%** |
| MAE on big-move matches | 0.168 | **0.111** (−34%) |
| Right direction on big moves | – | 84.9% |
| Median absolute error | **0.025** | 0.030 |

The model gains the most where demand is uncertain: MAE falls 16% in Ligue 1 and 13.5% in La Liga. The naive rule keeps a lower median error, because "same as last time" is exactly right for clubs that sell out every week.

![Predicted vs actual](images/predicted_vs_actual.png)

## Using the model: what is winning worth?

For every Serie A home match in 2025/26, the home team's form and standing were replaced with three scenarios: **struggling** (16th, 0.9 ppg), **mid-table** (10th, 1.4 ppg) and **European race** (4th, 1.9 ppg). Everything else stayed the same.

- Across the league, a European race adds about **+303 fans per home match** compared with mid-table. Struggling costs about **−230**.
- **Inter** gains the most in absolute terms (about +980 fans per match) despite a stadium that is 97% full on average. San Siro is the league's largest stadium and still has headroom for less attractive fixtures.
- **Clubs respond asymmetrically.** Lazio gains about 14,400 fans a season from success but loses only about 1,200 in a slump. Roma has more room to fall than to rise.

![Scenario effect by club](images/scenario_fans_by_club.png)

## Limitations

- **The LSTM adds little to typical accuracy.** A feed-forward network on the same features performs about as well on MAE; the sequence model helps mainly on unusual matches.
- **Distribution shift.** Post-COVID crowds are at record highs (test mean fill 0.87 vs 0.76 in training), so the model under-predicts, especially in Serie A.
- **Censoring.** In leagues that sell out most matches, true demand is unobserved.
- **Capacity estimates.** For about 10% of matches, capacity is the largest recorded crowd, which can understate the true figure.
- **Revenue figures** rely on published ticket price ranges and three price assumptions. They are not club financial data.

## Repository structure

```
box-office-football/
├── notebooks/
│   └── box_office_football.ipynb   # full pipeline: data prep → model → evaluation → experiments → scenarios
├── report/
│   └── Box_Office_Football_Report.pdf
├── images/                          # figures exported from the notebook
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

The notebook was built and run in **Google Colab with a T4 GPU**. Each training run takes about 10–40 seconds.

1. Open the notebook in Colab (or locally after `pip install -r requirements.txt`).
2. The dataset downloads automatically through `kagglehub`. Locally, you may need [Kaggle API credentials](https://github.com/Kaggle/kagglehub#authenticate).
3. The notebook mounts Google Drive to save trained model weights (`SAVE_DIR`). To run locally, set `SAVE_DIR` to a local folder and skip the `drive.mount` cell.
4. Run all cells. Random seeds are fixed for reproducibility.

## Tech stack

Python · PyTorch (LSTM, embeddings) · pandas · NumPy · scikit-learn · Matplotlib · seaborn · kagglehub · Google Colab

## Author

**Jose Miguel Argueta**, Master of Management Analytics, McGill University
[GitHub](https://github.com/josem-arguetad) · <https://www.linkedin.com/in/josem-arguetad/>
