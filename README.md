# thesis-duration-trial-simulation

Simulation for my bachelor's thesis (Aalto University, 2026). A trial comparing 12 and 36 months of a drug is simulated, and the same data are analysed with a Cox model and a discrete-time (Bernoulli) model.

Run

    pip install -r requirements.txt
    python main.py

`main.py` prints the tables and saves the figures to `figures/`. `analysis.ipynb` is a short notebook with the same models. It runs on its own, without the other files, and also makes the figures of the thesis.

Files

- `simulate.py` - simulates the trial
- `models.py` - Kaplan-Meier, Cox model, Bernoulli model
- `main.py` - runs everything
