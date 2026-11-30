# Next-Hour Household Electricity Forecasting with MLP, Vanilla RNN and LSTM

Nama : Albert Mario Laurent\
NIM : 2802479281

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alb138/household-power-forecasting-rnn-lstm/blob/main/household_power_forecasting.ipynb)

*Deep Learning, Session 9: RNN and LSTM Practice (BINUS University)*

This project forecasts how much electricity a household will use in the **next hour**, given the **previous 24 hours** of smart-meter readings. It compares three neural networks trained on identical inputs (a feed-forward **MLP**, a **Vanilla RNN** and an **LSTM**) against two naive baselines, using four years of real data from a house near Paris.

**Result in one table** (test set, 4,933 hours from Apr to Nov 2010; neural networks are the mean of 3 seeds):

| Method | MAE (kW) | RMSE (kW) | R² | RMSE vs persistence |
|---|---|---|---|---|
| Persistence ("next hour = this hour") | 0.389 | 0.588 | 0.32 | baseline |
| Feed-forward MLP | 0.354 | 0.495 | 0.52 | −16.0% |
| Vanilla RNN | 0.333 | 0.481 | 0.55 | −18.3% |
| **LSTM** | **0.325** | **0.468** | **0.57** | **−20.5%** |

All three networks beat the naive baselines. The two recurrent models beat the MLP, and the **LSTM is the most accurate and the most stable** across seeds.

## Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [References](#references)

---

## 1. Introduction

Many real-world signals are **sequences**: each value depends on the values before it. A standard feed-forward network (MLP) takes a fixed-size input vector and has no built-in notion of order. If you give it the last 24 hours, it treats "hour 3" and "hour 17" as unrelated columns.

A **Recurrent Neural Network (RNN)** reads a sequence one step at a time and keeps a hidden state that summarises what it has seen so far:

$$h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$$

The same weights are reused at every step, so the network learns *how the sequence evolves* instead of memorising positions. In practice, a vanilla RNN struggles to learn long-range dependencies, because gradients shrink (or explode) as they are multiplied back through many time steps (Bengio et al., 1994).

The **Long Short-Term Memory (LSTM)** network (Hochreiter & Schmidhuber, 1997) fixes this with a separate **cell state** $c_t$ and three gates:

| Gate | Role |
|---|---|
| Forget gate $f_t$ | decides what to erase from the cell state |
| Input gate $i_t$ | decides what new information to write |
| Output gate $o_t$ | decides what part of the cell state becomes the output $h_t$ |

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)$$

Because the cell state is updated additively, gradients flow back through time much more easily.

**Objectives of this project**

1. Apply RNN and LSTM to a real forecasting problem with real, imperfect data.
2. Compare **MLP vs Vanilla RNN vs LSTM** fairly: same input windows, same output head, same training procedure, three random seeds each.
3. Check whether any of them is actually useful by comparing against naive baselines that need no training.

---

## 2. Case Description

### The problem

Electricity has to be produced at the moment it is consumed, so knowing demand a little ahead of time has real value:

* **Home energy-management systems** decide when to run a dishwasher or water heater, or when to charge or discharge a home battery or EV, based on the expected load in the coming hour.
* **Utilities and demand-response aggregators** schedule supply and flexibility hour by hour. Forecasts built from individual smart meters can be summed into neighbourhood forecasts.
* **Households** can get early warnings about unusually high consumption.

Forecasting a *single* household is much harder than forecasting a whole city. A city's load is smooth because thousands of homes average out. One home's load jumps whenever someone switches on the oven or the water heater. This makes it a demanding test for sequence models.

### Task definition

> Given the last **24 hours** of household measurements (14 features per hour), predict the household's **mean global active power (kW) in the next hour**.

* Type: supervised **regression**, one step ahead.
* Input: a window $X \in \mathbb{R}^{24 \times 14}$. Output: $\hat{y}_{t} \in \mathbb{R}$ (kW).
* Success criteria: (1) beat the **persistence** baseline ("next hour = this hour"), the standard benchmark in load forecasting; (2) rank the three architectures on the same test set.

### Why RNN/LSTM fits this case

* The order of the readings matters: a rising load at 18:00 means something different from a rising load at 03:00.
* The data has strong **daily** and **yearly** cycles (Section 3), plus short-term momentum from appliances that stay on for a while.
* The MLP is included as a control. If it does as well as the recurrent models, the sequential structure is not being exploited.

### Pipeline

```mermaid
flowchart LR
    A["UCI raw data<br/>2,075,259 one-minute rows"] --> B["Clean + hourly resample<br/>34,589 hours"]
    B --> C["Add features<br/>remaining load + calendar sin/cos"]
    C --> D["24-hour windows<br/>X: 24 x 14, y: next-hour kW"]
    D --> E["Chronological split<br/>70% / 15% / 15%"]
    E --> M1["MLP"]
    E --> M2["Vanilla RNN"]
    E --> M3["LSTM"]
    E --> M4["Naive baselines"]
    M1 --> G["Test metrics<br/>MAE, RMSE, R², ramp-hour MAE"]
    M2 --> G
    M3 --> G
    M4 --> G
```

---

## 3. Data Description

### Source

| | |
|---|---|
| Dataset | **Individual Household Electric Power Consumption** |
| Provider | UCI Machine Learning Repository, dataset id 235 |
| Creators | Georges Hébrail, Alice Bérard |
| Link | <https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption> |
| DOI | [10.24432/C58K54](https://doi.org/10.24432/C58K54) |
| Location | one house in Sceaux, France (7 km from Paris) |
| Period | 16 Dec 2006 17:24 to 26 Nov 2010 21:02 (47 months) |
| Sampling | one reading per minute |
| Size | 2,075,259 rows × 9 columns (133 MB text file, 21 MB zip) |

The notebook downloads the zip straight from UCI, so no Kaggle account or manual upload is needed.

### Variables

| Column | Description | Unit |
|---|---|---|
| `Date`, `Time` | timestamp (dd/mm/yyyy, hh:mm:ss) | |
| `Global_active_power` | household minute-averaged active power, **the prediction target** | kW |
| `Global_reactive_power` | household minute-averaged reactive power | kW |
| `Voltage` | minute-averaged voltage | V |
| `Global_intensity` | minute-averaged current intensity | A |
| `Sub_metering_1` | kitchen: dishwasher, oven, microwave (hot plates run on gas) | Wh |
| `Sub_metering_2` | laundry room: washing machine, tumble drier, refrigerator, a light | Wh |
| `Sub_metering_3` | electric water heater and air conditioner | Wh |

### Data quality

* Every minute in the period has a row, but **25,979 minutes (1.25%) have no measurements** (stored as `?`).
* After hourly resampling, **432 hours (1.25%)** have fewer than 30 valid minutes. They form **13 gaps**; the longest lasts **120 hours** (5 days).

### Preprocessing

1. **Parse and index** by timestamp; `?` becomes `NaN`.
2. **Remaining load.** The dataset notes give `Global_active_power × 1000/60 − (Sub_metering_1 + Sub_metering_2 + Sub_metering_3)` as the energy (Wh per minute) used by appliances not covered by any sub-meter. It is added as an 8th measurement.
3. **Hourly resampling.** Minute values are averaged per hour, giving 34,589 hourly steps.
4. **Gap handling.** An hour with fewer than 30 valid minutes is flagged. Flagged hours are interpolated only to keep the series continuous. **Every window whose inputs or target touches a flagged hour is dropped**, so no model is trained or scored on made-up values.
5. **Calendar features.** Hour of day, day of week and day of year are each encoded as a sine/cosine pair (6 features). This way 23:00 is next to 00:00 and 31 December is next to 1 January. That gives **14 features** in total.
6. **Chronological split** (no shuffling across time, so the model never trains on the future):

   | Split | Period | Hours | Usable windows | Dropped (gaps) |
   |---|---|---|---|---|
   | Train (70%) | 16 Dec 2006 to 20 Sep 2009 | 24,212 | 23,858 | 330 |
   | Validation (15%) | 20 Sep 2009 to 24 Apr 2010 | 5,188 | 5,054 | 134 |
   | Test (15%) | 24 Apr 2010 to 26 Nov 2010 | 5,189 | 4,933 | 256 |

7. **Standardisation** with the mean and standard deviation of the **training** part only.
8. **Windowing.** Each sample is 24 consecutive hours × 14 features, and the target is the next hour's global active power.

### Exploratory analysis

![Daily mean load with the chronological split](images/01_overview.png)

![Average daily profile and monthly load](images/02_patterns.png)

Hourly global active power: mean **1.09 kW**, median **0.81 kW**, standard deviation **0.90 kW**, range **0.12 to 6.56 kW**. The distribution is right-skewed: a low base load with frequent short peaks.

* **Daily cycle.** On weekdays the load is about 0.4 kW overnight, jumps to about 1.7 kW at 07:00, drops during working hours, and peaks again at 20:00–21:00 (about 1.85 kW). On weekends there is no 07:00 spike, and the load stays high from late morning to a peak of about 2.0 kW around 19:00–20:00.
* **Yearly cycle.** December and January average about 1.5 kW. August averages only about 0.6 kW, most likely because the household is away on summer holiday (the long flat stretch in August 2008 is clearly visible).
* **Implication for evaluation.** The test period (late April to November 2010) is mostly the low-load half of the year, while the validation period is mostly winter.

---

## 4. Performance Analysis

### 4.1 Experimental setup

To keep the comparison fair, the three networks differ **only** in the layer that reads the 24-hour window.

| Setting | Value |
|---|---|
| Input / output | 24 h × 14 features → next-hour global active power (kW) |
| Sequence layer | MLP: `Flatten → Dense(64, relu)` · Vanilla RNN: `SimpleRNN(64)` · LSTM: `LSTM(64)` |
| Shared head | `Dense(32, relu) → Dense(1)` |
| Parameters | MLP 23,681 · Vanilla RNN 7,169 · LSTM 22,337 |
| Loss / optimiser | MSE / Adam, learning rate 1e-3, batch size 128 |
| Regularisation | early stopping on validation loss (patience 6, best weights restored); learning rate halved after 3 epochs without improvement |
| Repeats | 3 seeds per model (42, 123, 2024); mean ± standard deviation reported |
| Hardware | laptop CPU (TensorFlow 2.21); 4.5 minutes for the whole notebook |

**Metrics** (all in kW on the test set, after undoing the scaling):

* **MAE**, the average absolute error. Easy to read: "off by 0.33 kW on average".
* **RMSE** squares errors before averaging, so it punishes large misses such as a missed evening peak.
* **R²**, the share of the variance in the actual load that the forecast explains (1 = perfect, 0 = no better than predicting the mean).
* **Ramp-hour MAE**, the MAE on the 20% of test hours where the load changed the most from the previous hour. This is where forecasting is most needed and where persistence is weakest.

### 4.2 Results

| Method | MAE (kW) | RMSE (kW) | R² | Ramp-hour MAE (kW) | Params | Epochs | Train time / run |
|---|---|---|---|---|---|---|---|
| Persistence | 0.3891 | 0.5883 | 0.320 | 1.1082 | – | – | – |
| Same hour yesterday | 0.5132 | 0.7638 | −0.146 | 0.7246 | – | – | – |
| MLP | 0.3542 ± 0.0047 | 0.4945 ± 0.0042 | 0.520 ± 0.008 | 0.7073 ± 0.0169 | 23,681 | 11 | 8 s |
| Vanilla RNN | 0.3329 ± 0.0048 | 0.4809 ± 0.0053 | 0.545 ± 0.010 | 0.7118 ± 0.0140 | 7,169 | 16 | 22 s |
| **LSTM** | **0.3253 ± 0.0067** | **0.4679 ± 0.0015** | **0.570 ± 0.003** | **0.6799 ± 0.0078** | 22,337 | 14 | 41 s |

<details>
<summary>Per-seed results</summary>

| Model | Seed | Epochs | MAE (kW) | RMSE (kW) | R² | Ramp-hour MAE (kW) |
|---|---|---|---|---|---|---|
| MLP | 42 | 12 | 0.3503 | 0.4951 | 0.518 | 0.6992 |
| MLP | 123 | 12 | 0.3528 | 0.4900 | 0.528 | 0.6960 |
| MLP | 2024 | 9 | 0.3594 | 0.4983 | 0.512 | 0.7267 |
| Vanilla RNN | 42 | 13 | 0.3292 | 0.4769 | 0.553 | 0.7247 |
| Vanilla RNN | 123 | 17 | 0.3311 | 0.4789 | 0.549 | 0.7137 |
| Vanilla RNN | 2024 | 19 | 0.3384 | 0.4870 | 0.534 | 0.6970 |
| LSTM | 42 | 13 | 0.3320 | 0.4693 | 0.567 | 0.6715 |
| LSTM | 123 | 12 | 0.3251 | 0.4680 | 0.570 | 0.6869 |
| LSTM | 2024 | 16 | 0.3186 | 0.4663 | 0.573 | 0.6812 |

</details>

![Test MAE and RMSE per method](images/03_test_metrics.png)

### 4.3 Analysis

**1. All three networks are useful.** Each one beats both naive baselines on MAE, RMSE and R². The LSTM lowers RMSE from 0.588 to 0.468 kW (−20.5%) and MAE from 0.389 to 0.325 kW (−16.4%). It also nearly doubles the explained variance (R² 0.32 → 0.57). "Same hour yesterday" is the worst method overall (negative R²): a household's routine is not regular enough to simply copy yesterday.

**2. Reading the window in order matters (RNN vs MLP).** The Vanilla RNN beats the MLP on every seed, for both MAE (0.333 vs 0.354 kW, −6.0%) and RMSE (0.481 vs 0.495 kW, −2.8%). It does this with **3.3× fewer parameters** (7,169 vs 23,681). The MLP has to learn a separate weight for every (hour, feature) position. The RNN reuses one set of weights at every step, which is a better inductive bias for time series and generalises better.

**3. The LSTM is the best and most consistent model (LSTM vs RNN).** It has the lowest mean on all four metrics. All three LSTM runs have a lower RMSE (0.466–0.469) than every Vanilla RNN run (0.477–0.487) and every MLP run (0.490–0.498), and its RMSE spread across seeds is about 3× smaller than the RNN's (±0.0015 vs ±0.0053). The gain over the Vanilla RNN is modest, though: −2.3% MAE and −2.7% RMSE. On MAE alone, the weakest LSTM run (0.332) is slightly behind the two best RNN runs (0.329 and 0.331). This is expected: a 24-step window is short, so the vanishing-gradient problem that LSTMs were designed for is mild here. The LSTM's advantage is largest where it matters most, on **ramp hours** (0.680 vs 0.712 kW, −4.5%). There its gates can decide how much of the recent trend to keep. Interestingly, the Vanilla RNN is *not* better than the MLP on ramp hours.

**4. Where the errors come from.**

![Test MAE by hour of day](images/06_error_by_hour.png)

* **07:00 is the hardest hour.** Persistence fails badly at about 0.75 kW MAE, because it cannot know the household is waking up. All networks cut this to about 0.44–0.48 kW, because the calendar features and the overnight pattern tell them a morning jump is coming.
* **The evening (18:00–23:00)** is the second error peak. Here the two recurrent models are consistently a little better than the MLP.
* **At night (02:00–05:00)** the load is flat, and every method, including persistence, is about equally good. There is nothing left to learn.

![A typical test week](images/05_test_week.png)

The week above is the *median* week for the LSTM: of the 26 gap-free test weeks, half have lower error and half higher (weekly LSTM MAE ranges from 0.155 to 0.454 kW; this week is 0.328). All models follow the daily rhythm and the timing of the evening peaks. However, they **underestimate sharp spikes** such as the 2.9 kW peak on 22 July, and often react one hour late. A sudden spike (an oven or water heater switching on) is not predictable from the previous 24 hours. A model trained on MSE therefore learns to predict a smoothed, "expected" value instead. This is why R² stays at 0.57: about 43% of the variance in a single household's hourly load is not explained by its previous 24 hours.

**5. Training behaviour.**

![Learning curves](images/04_learning_curves.png)

All models reach their best validation loss early (epoch 6–7 for seed 42). After that, training loss keeps falling while validation loss creeps up, which is the start of overfitting, so early stopping restores the best weights. The MLP overfits the fastest and has the largest gap between training and validation loss. Its best validation MSE (0.358) is also clearly worse than the RNN's (0.337) and the LSTM's (0.324).

**6. Cost.** The LSTM takes about 5× longer to train than the MLP (41 s vs 8 s per run on a CPU) because its four gates are computed step by step. At this data size all three are cheap, so the LSTM's accuracy gain comes almost for free.

### 4.4 Limitations

* **One household.** The results describe one home near Paris. Other homes may behave differently, especially in a tropical climate like Indonesia's, where air conditioning rather than winter drives the peaks.
* **One step ahead only.** Scheduling batteries or appliances usually needs a 24-hour-ahead forecast, which is harder.
* **No tuning.** All models use the same size (64 units) for fairness. Each could be tuned separately, for example with a longer look-back (168 h for the weekly cycle), more units, or dropout.
* **No weather data.** The dataset has no outdoor temperature, which drives heating load.
* **Season shift.** Validation is mostly winter and test is mostly summer/autumn, so the test scores also measure how well the models generalise across seasons.

### 4.5 Conclusion

Recurrent networks are a good fit for short-term household load forecasting. On the same 24-hour windows, the **LSTM** gives the most accurate and most stable next-hour forecasts (MAE 0.325 kW, RMSE 0.468 kW, R² 0.57), 20.5% better than persistence in RMSE. The **Vanilla RNN** comes close with only a third of the parameters. The **feed-forward MLP** is the weakest network, because flattening the window throws away the order of the hours. The remaining error is dominated by sudden appliance spikes that no model can foresee from the past alone. Natural next steps are multi-step (24 h ahead) forecasting, a 168-hour look-back, weather inputs, and a GRU or 1-D CNN for comparison.

---

## 5. Coding

All code is in one Colab notebook: [`household_power_forecasting.ipynb`](household_power_forecasting.ipynb). It is committed **with its outputs**, so you can read the results on GitHub without running anything.

### Repository structure

```
household-power-forecasting-rnn-lstm/
├── household_power_forecasting.ipynb   # full pipeline: data -> models -> evaluation
├── images/                             # figures generated by the notebook (used in this README)
├── requirements.txt                    # only needed outside Colab
├── .gitignore                          # keeps the downloaded dataset out of git
└── README.md                           # this documentation
```

### How to run

**Google Colab (recommended).** Click the *Open in Colab* badge at the top, then *Runtime → Run all*. The dataset downloads automatically. A full run with 3 models × 3 seeds took 4.5 minutes on a laptop CPU. Colab's free CPU is slower, so expect around 10 minutes there; a GPU runtime is faster.

**Locally**

```bash
git clone https://github.com/Alb138/household-power-forecasting-rnn-lstm.git
cd household-power-forecasting-rnn-lstm
pip install -r requirements.txt jupyter
jupyter notebook household_power_forecasting.ipynb
```

Tested with Python 3.10, TensorFlow 2.21 / Keras 3.12, pandas 2.3, scikit-learn 1.7 and matplotlib 3.10.

### Notebook walkthrough

| # | Section | What happens |
|---|---|---|
| 1 | Setup | imports, settings (`LOOKBACK=24`, seeds, epochs), plot style |
| 2 | Load the data | download the zip from UCI, parse 2.07 M rows, missing-value summary |
| 3 | Preprocessing | remaining-load feature, hourly resampling, gap flags, calendar features |
| 4 | EDA | split boundaries, daily/yearly patterns (figures 1–2) |
| 5 | Scaling and windowing | train-only standardisation, `(24, 14)` windows, gap-free filtering |
| 6 | Baselines and metrics | persistence, same hour yesterday, MAE/RMSE/R²/ramp-hour MAE |
| 7 | Models | the three Keras models |
| 8 | Training | 3 models × 3 seeds with early stopping |
| 9 | Results | summary table, per-seed table, figures 3–6 |
| 10 | Conclusion | findings |

### Key code

**Windowing without loops.** `sliding_window_view` builds all windows at once, and a second sliding window over the gap flags drops any sample that touches imputed data:

```python
X_all = sliding_window_view(scaled, LOOKBACK, axis=0)[:-1].transpose(0, 2, 1)  # (samples, 24, 14)
t_all = np.arange(LOOKBACK, n)                                                  # hour being predicted
y_all = scaled[LOOKBACK:, FEATURES.index(TARGET)]
clean = ~sliding_window_view(hour_missing, LOOKBACK + 1).any(axis=1)            # no gap in inputs or target
```

**The three models.** They share the same input and the same `Dense(32) → Dense(1)` head; only the sequence-reading layer changes:

```python
def build_mlp():
    return keras.Sequential([
        keras.Input((LOOKBACK, n_feat)),
        layers.Flatten(),                      # 24 x 14 -> 336 values, order is lost
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ], name="MLP")

def build_rnn():
    return keras.Sequential([
        keras.Input((LOOKBACK, n_feat)),
        layers.SimpleRNN(64),                  # h_t = tanh(W x_t + U h_{t-1} + b)
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ], name="Vanilla_RNN")

def build_lstm():
    return keras.Sequential([
        keras.Input((LOOKBACK, n_feat)),
        layers.LSTM(64),                       # gated cell state
        layers.Dense(32, activation="relu"),
        layers.Dense(1),
    ], name="LSTM")
```

**Training loop.** Every model gets the same optimiser, loss, callbacks and seeds:

```python
for name, build in BUILDERS.items():
    for seed in SEEDS:                                   # [42, 123, 2024]
        keras.utils.set_random_seed(seed)
        model = build()
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
        ]
        model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=60,
                  batch_size=128, callbacks=callbacks, verbose=0)
        pred = model.predict(X_te).ravel() * y_std + y_mean   # back to kW
```

**Baselines and metrics.**

```python
baseline_preds = {
    "Persistence": target_kw[t_te - 1],           # next hour = this hour
    "Same hour yesterday": target_kw[t_te - 24],
}
ramp = np.abs(target_kw[t_te] - target_kw[t_te - 1])
ramp_mask = ramp >= np.quantile(ramp, 0.80)       # the 20% of hours with the biggest change
```

---

## References

1. Hébrail, G., & Bérard, A. (2006). *Individual Household Electric Power Consumption* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54
2. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780.
3. Elman, J. L. (1990). Finding structure in time. *Cognitive Science, 14*(2), 179–211.
4. Bengio, Y., Simard, P., & Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks, 5*(2), 157–166.
5. Kong, W., Dong, Z. Y., Jia, Y., Hill, D. J., Xu, Y., & Zhang, Y. (2019). Short-term residential load forecasting based on LSTM recurrent neural network. *IEEE Transactions on Smart Grid, 10*(1), 841–851.
6. Keras documentation: [SimpleRNN](https://keras.io/api/layers/recurrent_layers/simple_rnn/), [LSTM](https://keras.io/api/layers/recurrent_layers/lstm/).
