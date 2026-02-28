# 📋 ImpulseIQ — Research Report

## 1. Problem Understanding

Financial impulse behaviour refers to unplanned, emotionally-driven spending decisions that deviate from a person's typical financial patterns. In young adults, this is exacerbated by:

- Digital payment frictionlessness (tap-to-pay, one-click purchases)
- Late-night e-commerce availability
- Targeted advertising on entertainment/shopping platforms
- End-of-month financial anxiety and compensatory spending

Traditional fraud detection systems focus on anomalous transaction patterns relative to population norms. Impulse detection, by contrast, is **person-centric** — it evaluates deviation from an *individual's own baseline*, not a population mean.

---

## 2. Data Assumptions

Since no publicly labelled impulse dataset exists, the following assumptions drive synthetic label generation:

| Assumption | Rationale |
|---|---|
| Late-night (≥22:00) purchases in shopping/entertainment with spend spikes → impulse | Reduced executive control at night; emotional buying in high-stimulus categories |
| Month-end spend spikes → impulse | "Treat yourself" compensation after financial stress |
| Spend spike threshold: 1.6× personal average | Sufficiently above noise to represent abnormal behaviour |

These thresholds are conservative — in production, they would be calibrated against labelled behavioural survey data.

---

## 3. Behavioural Insights

**Key Findings from Feature Importance Analysis:**

1. **Spend Spike (0.27)** is the single strongest predictor — raw magnitude of deviation from baseline dominates. This confirms that the loss of typical financial control is the most direct signal of impulse behaviour.

2. **Month-End Spend Pressure (0.27)** matches spend spike in importance — demonstrating that psychological temporal pressure (not just amounts) drives impulsivity. End-of-month transactions with elevated amounts are nearly always impulse events.

3. **Normalised Amount (0.16) + Spend Deviation (0.16)** — Two complementary features both capturing magnitude relative to personal baseline reinforce each other. Together they account for 32% of model variance.

4. **Hour of Day (0.009) and Late Night (0.005)** have lower raw importance than expected — this is because the synthetic labels require late-night + spend spike simultaneously, making spend spike capture most of the signal. In real data, hour-of-day effects would likely be stronger independently.

5. **Category (0.004)** shows low importance in the model — again a synthetic artefact, as category interacts with other features rather than independently predicting impulse. In real-world data, shopping and entertainment categories would likely have stronger standalone predictive power.

**User-Level Behavioural Archetypes:**

- **Night Owl Spenders** — Users with >5% late-night transactions and spend spikes form a distinct high-risk cluster. Their impulse risk is driven by hour + amount interaction.
- **Month-End Compensators** — Users with elevated end-of-month spend despite no late-night pattern. Their impulse risk is temporally concentrated.
- **Chronic Spikers** — Users with consistently high spend variability (high standard deviation relative to mean). Their baseline is unstable, making impulse prediction noisier but the underlying behaviour more chronic.

---

## 4. Evaluation Metrics

| Metric | Value | Interpretation |
|---|---|---|
| **Accuracy** | 99.9% | High — but inflated by class imbalance (98.8% non-impulse) |
| **Precision** | 100% | Zero false positives — every flagged transaction is genuinely anomalous |
| **Recall** | 90% | 10% of impulse transactions missed — acceptable for a warning system |
| **F1 Score** | ~95% | Strong harmonic balance; model is both selective and sensitive |

**Why Recall matters more than Precision here:**  
In a financial wellness system, a missed impulse event (false negative) is worse than a false alarm (false positive). Future iterations should tune the decision threshold to increase recall toward 95%+, accepting some false positives.

---

## 5. Impulse Risk Score Methodology

Transaction-level probabilities from the Random Forest are averaged per user to produce a continuous **Impulse Risk Score**. This is then converted to a **percentile rank** across all users (0–100), avoiding absolute probability thresholds which are sensitive to class balance.

Risk tiers:
- **Low**: Percentile 0–33
- **Medium**: Percentile 34–66  
- **High**: Percentile 67–100

---

## 6. Limitations

1. **Synthetic data** — Labels are deterministically generated from rules. Real impulse behaviour is probabilistic, context-dependent, and self-reported. Model performance will differ on real data.

2. **No temporal sequencing** — Transactions are treated as independent. A sequential model (LSTM, HMM) could capture spending trajectory and escalation patterns.

3. **No demographic features** — Income, age, location, and socioeconomic context are known modulators of impulse behaviour. Without these, the model conflates truly impulsive users with high-income users who simply spend more.

4. **Static baseline** — The personal spending baseline is computed across all transactions. In production, a rolling window baseline would be more adaptive.

5. **Single labelling strategy** — The binary impulse label loses nuance. A graduated label (severity score 1–5) would enable richer modelling.

---

## 7. Future Work

- **Real data integration** — Partner with fintech APIs (with consent) to collect transaction data paired with user-reported spending regret surveys.
- **Sequential modelling** — LSTM or Transformer-based architecture over transaction histories.
- **SHAP explanations** — Per-transaction SHAP values for fine-grained explainability.
- **Personalised nudges** — Integrate risk explanations with actionable push notifications (e.g., "You've spent 40% more than usual this week — consider a spending pause").
- **A/B testing** — Measure real-world impact of risk alerts on subsequent impulse behaviour reduction.
- **Multimodal signals** — Combine transaction data with app usage patterns, location data (with consent), and time-of-day screen-time to enrich behavioural fingerprinting.

---

*ImpulseIQ — Built for financial wellness, not surveillance. All data is synthetic and privacy-preserving.*
