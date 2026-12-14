# Safety Risk Modeling: Workplace Injuries & Drunk Driving

Two statistical modeling case studies from the **Safety Management for Engineers** course at Ariel University: a classification model for the risk of a workplace injury, and a count model for drunk-driving cases on road segments.

**Team:** Doron Shalmiav, Hagai Barak, Ziv Nagad

**Tools:** Python · Pandas · statsmodels · scikit-learn · SciPy · Matplotlib · Seaborn

---

## Part 1: Predicting workplace injuries (logistic regression)

📓 [`part1_workplace_injuries.ipynb`](part1_workplace_injuries.ipynb) · data: 2,000 toy-factory workers

**Question:** what is the probability that a worker gets injured, given age, experience, worker rank, shift hour, day, month, toy type and factory?

**What we did**
- EDA: correlations between continuous variables, accident rates by day and toy type, class balance (83% of workers had an accident, so the data is heavily imbalanced)
- Dummy encoding, 70/30 train–test split
- **Stepwise logistic regression** (p-value based), compared with the full model on AIC/BIC
- Chose a classification threshold for a required sensitivity, evaluated with **ROC/AUC**, and measured each variable's contribution by removing it and comparing AUCs

**Key results**
- Stepwise kept **9 of 27** variables and improved both AIC (982.6 → 969.9) and BIC (1129.4 → 1022.4)
- **AUC = 0.853** on the test set. A threshold of 0.792 catches 80% of injuries
- **Experience** is the strongest predictor: removing it drops the AUC to 0.801. `worker_rank` was left out because it is almost perfectly correlated with experience (r = 0.985)
- Working on puzzles cuts the odds of injury by about 63% compared with the baseline toy types (odds ratio 0.37, constant across ages)

![ROC comparison](images/roc_comparison.png)

## Part 2: Predicting drunk-driving cases (OLS vs. Poisson regression)

📓 [`part2_drunk_driving.ipynb`](part2_drunk_driving.ipynb) · data: 10,000 road segments

**Question:** how many drunk drivers will be caught on a road segment, and under which conditions? The goal is to help a road-safety authority and the police decide where to focus enforcement.

**What we did**
- EDA: right-skewed count distribution with 20.5% zeros, and variance (23.9) far above the mean (4.74)
- Linear and second-degree polynomial **OLS**, with full assumption checks: residual plots, Q-Q plot, **VIF**, negative predictions
- **Poisson regression (GLM)**, interpreted through incidence rate ratios (IRR)
- Four tests of Poisson fit: mean vs. variance by bucket, Pearson residuals, dispersion parameter, χ² goodness-of-fit

**Key results**
- OLS breaks every assumption it needs: heteroscedasticity, non-normal residuals, multicollinearity (age ↔ license years, r = 0.84), and **419 negative predictions** for a count. The polynomial terms add almost nothing (R² 0.339 → 0.340, worse BIC)
- Poisson IRRs: each extra km of road adds **+7.1%** expected cases, each year of license tenure is **−8.9%**, and **night** has **+10%** compared with the afternoon
- Poisson is still not a good fit: the dispersion parameter is **3.34**, and 17.2% of Pearson residuals fall outside ±2 (vs. 5% expected). The next step would be a **negative binomial** (possibly zero-inflated) model

![Variance vs mean](images/poisson_mean_vs_variance.png)

---

## Running the notebooks

```bash
pip install -r requirements.txt
jupyter notebook
```

The datasets in `data/` were provided by the course. The notebooks' explanations are written in Hebrew.
