# IPL Win Probability

Predicts the chasing team's chance of winning an IPL match after every ball, and compares bowlers for the next over. Built with scikit-learn, PyTorch and Streamlit.

![Win probability during a chase](docs/replay.png)

## What it does

- **Replay:** win probability through any chase since 2008, with the deliveries that changed it most.
- **Custom prediction:** the chance from a score, wickets, balls left and target, and how the next over could change it.
- **Strategy:** the expected chance after an over from each bowler you select.

## Results

Trained on seasons up to 2022, tuned on 2023 and 2024, and tested on 2025 and 2026 (138 matches, 15,776 deliveries). Every match is in one split only.

| Model | ROC AUC (95% interval) | Brier score |
| --- | --- | --- |
| Always the average win rate | 0.50 | 0.247 |
| Logistic regression | 0.910 (0.870 to 0.942) | 0.137 |
| LSTM on the last 12 deliveries | 0.912 (0.869 to 0.944) | 0.137 |

The LSTM is not measurably better (difference in AUC between -0.007 and 0.010), so the app uses logistic regression.

Results vary by season. Training only on earlier seasons, logistic regression scores between 0.81 (2018) and 0.95 (2026). All figures are in [models/results.json](models/results.json).

![Calibration](docs/calibration.png)

Both models underestimated chasing teams in 2025 and 2026: when they gave a 55% chance, the chase succeeded about 76 to 80% of the time.

### Correction to earlier results

Versions before December 2026 reported an AUC of 0.79 for logistic regression and 0.83 for the LSTM. Those figures were wrong. Teams were sorted by name, so the wrong side was treated as chasing in 572 of 1,164 matches, and deliveries from the same match appeared in both training and test data.

## Run it

You need Python 3.11 or later.

```bash
git clone https://github.com/bayesed-opinion/cricket-win-probability.git
cd cricket-win-probability
pip install -r requirements-train.txt
python scripts/download_data.py
python -m src.pipeline
streamlit run app/Home.py
```

The download is about 5 MB. The pipeline takes a few minutes on a laptop CPU and retrains both models.

Run the tests with `pip install -r requirements-dev.txt` and `pytest`.

## Method

1. `src/prepare_data.py` reads Cricsheet's match files into one row per delivery.
2. `src/features.py` works out runs needed, balls left, wickets and run rates after each delivery. Wides and no-balls do not use up a ball.
3. `src/bowlers.py` calculates runs and wickets per legal ball for bowlers with at least 120.
4. `src/train.py` trains and tests both models. `src/lstm.py` holds the network.

Of 1,243 matches, 25 without a winner and 33 with a reduced target are left out.

## Limitations

- Only the second innings is modelled.
- The model does not know the venue, pitch, weather or which batters are left.
- The strategy page assumes bowlers perform at their career average, whatever the phase of the match or the batter.

## Data and licence

Match data from [Cricsheet](https://cricsheet.org), under the [Open Data Commons Attribution Licence](https://opendatacommons.org/licenses/by/1-0/). Code under the [MIT licence](LICENSE).
