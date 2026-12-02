# Customer Churn Prediction and Campaign Targeting

**English** | [Türkçe](README.tr.md)

A system that predicts which customers of a telecom company will leave, and answers the real question:
**whom should we target with a retention campaign to maximize profit?**

Churn models are usually evaluated by accuracy, but what matters to the company is money. Targeting everyone is expensive
(customers who would stay anyway also get a discount), and targeting no one loses customers. In this project I converted
the model's probabilities into expected profit per customer and compared campaign strategies.

- A comparison of 4 models (logistic regression, Random Forest, XGBoost, LightGBM)
- A probability calibration check (since the profit calculation relies on the probability itself)
- A campaign profit model, strategy comparison and sensitivity analysis on the assumptions
- Per-customer "why at risk" explanations with SHAP
- FastAPI service (single customer and batch campaign list), tests, Dockerfile

## Data

[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers, 26.5% of whom left.
Demographics, tenure, contract type, internet and add-on services, payment method, monthly and total charges.
60% training / 20% validation / 20% test, with the same churn rate in each split. Model selection, calibration and the share
of customers to target were decided on the validation set; the results below are on the test set (1,409 customers, 374 of whom left).

## Results

### Model comparison

| Model | Validation ROC-AUC | Validation PR-AUC | Test ROC-AUC |
| --- | --- | --- | --- |
| **Logistic Regression** (selected) | **0.860** | 0.678 | **0.832** |
| XGBoost | 0.858 | 0.680 | 0.832 |
| Random Forest | 0.857 | 0.672 | 0.832 |
| LightGBM | 0.850 | 0.671 | 0.820 |

The tree models could not beat logistic regression. The data is small and the relationships are largely linear (contract
type, tenure); in that case the simple, interpretable model is preferred.

### Calibration

The profit calculation uses probabilities such as "this customer will leave with 40% probability" directly, so the
probabilities need to be realistic. I tried sigmoid calibration on the validation set; since logistic regression was
already well calibrated, it made no difference (test Brier score 0.1415 → 0.1420).

![calibration](reports/figures/kalibrasyon.png)

### Campaign profit

Assumptions (`src/kampanya.py`):
- A targeted customer is offered 1 month of free service, plus a contact cost of $5 per person.
- A customer who would leave stays with 30% probability thanks to the offer; if they stay, 12 months of revenue are kept.
- A customer who would stay anyway also accepts the offer, so the free month is wasted.

On the test set (1,409 customers):

| Strategy | Profit |
| --- | --- |
| Target no one | $0 |
| Target everyone | $23,106 |
| 569 random customers | $9,468 |
| **Model: riskiest 40% (569 customers)** | **$53,400** |
| Model: customers with positive expected profit (579 customers) | $52,788 |

By reaching only 40% of customers, the model brings **2.3 times** the profit of targeting everyone.
The share to target (40%) was chosen on the validation set and applied unchanged to the test set.

![profit curve](reports/figures/kar_egrisi.png)

If the persuasion rate assumption changes (with the rule expected profit per customer > 0):

| Persuasion rate | Customers targeted by the model | Model profit | Profit of targeting everyone |
| --- | --- | --- | --- |
| 10% | 309 | $6,386 | -$38,855 |
| 20% | 494 | $26,060 | -$7,874 |
| 30% | 579 | $52,788 | $23,106 |
| 50% | 696 | $105,586 | $85,068 |

The less effective the campaign, the more important model-based targeting becomes: at a 10-20% persuasion rate,
targeting everyone loses money while the model still makes a profit.

### Who leaves and why? (SHAP)

![feature importance](reports/figures/shap_onem.png)

The most influential features are tenure, contract type, total charges, internet type and the online security service.
New customers on monthly contracts, with fiber internet and paying by electronic check are the riskiest group; those with
online security and tech support services are more loyal.

![example customer](reports/figures/shap_ornek_musteri.png)

## API

```bash
uvicorn api.app:app      # http://127.0.0.1:8000/docs
```

| Endpoint | Description |
| --- | --- |
| `GET /saglik` | Service status |
| `POST /musteri` | Single customer: churn probability, risk level, campaign recommendation, reasons |
| `POST /kampanya` | Customer list: whom to target, total expected profit |

Example response:

```json
{"churn_olasiligi": 0.8717, "risk": "yüksek", "kampanya_onerisi": true, "beklenen_kampanya_kari": 253.34,
 "nedenler": [{"ozellik": "Abonelik süresi (ay)", "deger": "1", "etki": 1.537},
              {"ozellik": "İnternet türü", "deger": "Fiber optic", "etki": 0.407},
              {"ozellik": "Sözleşme", "deger": "Month-to-month", "etki": 0.346}]}
```

(Churn probability 0.87, high risk, campaign recommended with an expected profit of $253; the top reasons are tenure of
1 month, fiber optic internet and a month-to-month contract.)

With Docker:

```bash
docker build -t customer-churn-prediction .
docker run -p 8000:8000 customer-churn-prediction
```

## Running

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Download `Telco-Customer-Churn.csv` from [IBM's repository](https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data)
and put it in `data/`.

```bash
python -m src.egit        # models, calibration, campaign results
python -m src.acikla      # SHAP figures
python -m src.cikarim     # SHAP background sample for the API
pytest
```

## Project structure

```
src/
  veri.py        data loading, features, split
  modeller.py    compared models (pipelines including preprocessing)
  kampanya.py    campaign profit model
  egit.py        training, calibration, strategy comparison
  acikla.py      SHAP; one-hot columns are grouped under the original feature
  cikarim.py     customer scoring (for the API)
api/app.py       FastAPI service
tests/           API tests
models/          calibrated model, SHAP background
reports/         results and figures
```

## Limitations

- The campaign effect (persuasion rate) is an assumption; in practice it should be measured with an A/B test. Even better
  would be an uplift model that directly predicts for whom the campaign works; that requires campaign history data.
- I used 12 months of charges as revenue; real customer lifetime value (profit margin, expected tenure) would be more accurate.
- The data is a single snapshot; since the time of leaving is unknown, the question "when will they leave" (survival
  analysis) cannot be answered.

## Author

Batın Dikilitaş, Kocaeli University, Artificial Intelligence and Machine Learning
