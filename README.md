# Phishing URL Detector: what a 99.7% score was hiding

A machine learning model that flags phishing links from the text of the URL alone, without ever opening the page.

I work in cyber threat intelligence. A big chunk of my week is chasing fake banking and wallet sites that copy real brands, so I wanted to see how far a lightweight, URL-only model could actually go. The catch was that I wanted to test it the way it gets used in real life: on links it has never seen before.

The most useful thing I found had nothing to do with the model. It was that the normal way everybody tests on this dataset produces a score that barely means anything.

![Results](reports/figures/01_shortcut_vs_fair.png)

## Summary

| Experiment | What it tests | F1 (phishing) | False-positive rate |
|---|---|---|---|
| A. One-line rule | `if URL starts with "https://www." → legitimate` | 0.988 | 0.0% |
| A. Naive model | Character model on the full URL, random split | 0.997 | 0.0% |
| B. Fair model | Hostname only, duplicates removed, split by domain | 0.863 | 2.4% |
| C. External test | Model B on today's live phishing + popular real sites | 0.504 | 16.0% |
| D. Improved model | Broader legitimate training data, same external test | **0.833** | **2.9%** |

## 1. The shortcut

The [PhiUSIIL dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) has 235,795 URLs and gets used everywhere for phishing detection. Papers report accuracy north of 99% on it all the time.

Then I actually looked at the data. **Every single legitimate URL in it, all 134,850 of them, has the shape `https://www.example.com` with no path.** Only 2.4% of the phishing URLs start that way. So you don't even need a model. A one-line rule hits an F1 of 0.988, and a character model on the full URL gets to 0.997. Neither one has learned the first thing about phishing. What they've learned is how somebody collected the dataset.

## 2. A fair test

To kill the shortcut, I did three things:

1. **Cut every URL down to its hostname.** No scheme, no `www.`, no port, no path. Now `https://www.paypal.com` and `paypal.com` look identical.
2. **Removed duplicates** and any hostname that showed up under both labels. That left 219,036 unique hosts, 84,244 of them phishing.
3. **Split by registered domain, not by row.** No domain gets to sit in both training and test. Skip this and the model just memorises `evil-site.com` during training and then "recognises" `login.evil-site.com` in the test set. That isn't learning, it's cheating.

Then I trained two models and averaged their probabilities:

- **Gradient boosting on 19 hand-crafted features**: subdomain count, digits, hyphens, entropy, whether the TLD is a generic one, free-hosting platforms like `web.app` or `godaddysites.com`, brand names, and lure words like "verify" or "wallet". The code is in [`src/urlfeatures.py`](src/urlfeatures.py).
- **Logistic regression on character 2-to-5-grams** of the hostname, which catches patterns that are a pain to write out by hand.

| Model (held-out domains) | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Hand-crafted features + gradient boosting | 0.940 | 0.730 | 0.822 | 0.893 |
| Character n-grams + logistic regression | 0.927 | 0.803 | 0.861 | 0.934 |
| Average of both | 0.963 | 0.782 | 0.863 | 0.933 |

0.86 is a lot less pretty than 0.997. It's also a number I actually believe.

![What the model uses](reports/figures/03_feature_importance.png)

The features doing the heavy lifting are the same things I'd check by eye on the job: weird TLDs, deep subdomains, digits stuffed into the hostname, and pages sitting on free hosting.

## 3. Testing on data from somewhere else

A held-out split still comes out of the same bucket of data. So I built a second test set from sources that had nothing to do with PhiUSIIL:

- **264 phishing hosts** from the [OpenPhish](https://openphish.com/) community feed, pulled on 16 Nov 2026. That's roughly two years after PhiUSIIL was collected.
- **3,000 legitimate domains**, picked at random from ranks 10,001 to 500,000 of the [Tranco](https://tranco-list.eu/) top-sites list.

Anything already in the training data got stripped out.

The model still caught 95% of the live phishing. But it also flagged **16% of the real websites**. In practice that kills it, because no analyst keeps trusting a tool that cries wolf one time in six.

And the cause was the training data all over again. PhiUSIIL's "legitimate" sites are a narrow little sample, so the model had never seen enough ordinary domains, things like country TLDs or long brand names, to know they're perfectly normal.

## 4. The fix

I added about 40,000 more legitimate domains to the training set, this time from Tranco ranks 500,001 to 1,000,000. That range doesn't overlap the external test sample.

| External test | Precision | Recall | F1 | False-positive rate |
|---|---|---|---|---|
| Before | 0.343 | 0.951 | 0.504 | 16.0% |
| After | 0.744 | 0.947 | **0.833** | **2.9%** |

Recall held steady and false positives dropped by more than five times.

I also tried picking the decision threshold on the held-out set, aiming for at most 2% false positives there. That threshold (0.40) did worse on the external data, 6.6% false positives. Tuning on in-distribution data just didn't carry over, so the shipped model stays at 0.5.

![Confusion matrices](reports/figures/02_confusion_matrices.png)

## Try it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python src/download_data.py       # about 30 MB of downloads
python src/train.py               # about 5 minutes on a laptop
python src/predict.py "http://secure-login-gtbank-verify.web.app/" "https://www.wikipedia.org"
```

```
 0.999  PHISHING  secure-login-gtbank-verify.web.app
 0.077  looks ok  wikipedia.org
```

`predict.py` never visits the URL. It only reads the text.

## Limitations

- **Known false positives.** Very short, famous domains can land near 0.5. `github.com` scores 0.51. A real deployment would back the model with an allow-list of top domains.
- **The fix and the external test both lean on Tranco.** The two ranges don't overlap, but they come from the same source. So some of the improvement might be the model learning Tranco's style rather than anything general. A test on legitimate URLs from a third source, say real email or proxy logs, would settle it.
- **The external phishing set is small**, 264 hosts from a single day.
- **Hostname only.** I throw away the path and query string on purpose, to dodge the shortcut. Real phishing kits often leave tells there, like `/wp-content/`, `/login.php` or long tokens.
- **Free-hosting phishing is genuinely hard.** A host like `something.web.app` gets most of its signal from the platform name. The day attackers move to a platform the model hasn't seen, recall drops.

## What I would do next

- Add path and query features, using a dataset whose legitimate URLs also carry paths, and run the same shortcut check on it.
- Build a time-based evaluation: train on older phishing feeds, test on newer ones, and measure how fast the model rots.
- Pull in features from certificate transparency logs and domain registration age. Both are strong signals in real threat-intel work.
- Point it at brand impersonation of African banks and fintechs, which the global datasets barely touch. That's the part I care about most.

## Project layout

```
src/urlfeatures.py    hostname normalisation and the 19 hand-crafted features
src/train.py          experiments A to D, metrics, figures, saves the model
src/predict.py        command-line scoring
src/download_data.py  fetches the three public data sources
reports/results.json  every number in this README
reports/figures/      charts
```

## Data and credits

- Prasad, A. & Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning.* Computers & Security, 136. Dataset: UCI Machine Learning Repository, CC BY 4.0.
- OpenPhish community feed, https://openphish.com/
- Le Pochat, V. et al. (2019). *Tranco: A Research-Oriented Top Sites Ranking Hardened Against Manipulation.* NDSS. https://tranco-list.eu/

Built with Python, scikit-learn, pandas and matplotlib.

Author: AbdulAzeez Abiola AbdulHakeem, [LinkedIn](http://www.linkedin.com/in/ithelance) · [Medium](https://ithelance.medium.com/)
