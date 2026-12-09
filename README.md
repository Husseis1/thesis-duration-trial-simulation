# thesis-duration-trial-simulation

Simulation code for my bachelor's thesis *Measures of treatment effectiveness in randomised trials with time-varying treatment* (Aalto University, 2026).

A trial comparing 12 and 36 months of a drug is simulated, and the same data are analysed with the Cox proportional hazards model and a discrete-time Bernoulli model. The code reproduces every number, table and figure in Section 6 of the thesis.

## Run

    pip install -r requirements.txt
    python main.py

## Files

- `simulate.py` – simulates the trial
- `models.py` – Kaplan–Meier, Cox model, Bernoulli model
- `main.py` – runs all analyses, prints the tables and saves the figures to `figures/`
- `analysis.ipynb` – notebook with the main steps
