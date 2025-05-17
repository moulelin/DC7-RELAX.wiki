# 🔹 Bayesian Neural Networks (BNNs)

Bayesian Neural Networks (BNNs) extend standard neural networks by treating the weights and biases as **probability distributions** instead of deterministic values. This allows the model to naturally capture **uncertainty** in its predictions.

---

## 🧠 Motivation

Traditional neural networks predict a single point value and do not account for uncertainty. However, real-world scenarios often involve:

- Noisy or incomplete data
- Distribution shift or out-of-distribution inputs
- The need for confidence-aware decisions

**BNNs aim to answer: _"How confident is the model?"_**

> ✅ Instead of learning a single weight \( \theta \), BNNs learn a posterior distribution \( p(\theta \mid \mathcal{D}) \).

---

## 📐 Model Overview

A typical BNN places a prior over weights and updates it using Bayes' rule:

\[
p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta) \cdot p(\theta)}{p(\mathcal{D})}
\]

Because exact inference is intractable, approximate methods are used:
- Variational Inference
- Monte Carlo sampling (e.g. MCMC)

**Illustration:**  
![BNN structure](images/bnn_structure.png)

---

## ⚙️ Variational BNNs

Variational BNNs use a parametric distribution \( q_\phi(\theta) \) to approximate the true posterior \( p(\theta \mid \mathcal{D}) \), and optimize the Evidence Lower Bound (ELBO):

\[
\mathcal{L}_{\text{ELBO}} = \mathbb{E}_{q_\phi(\theta)}[\log p(\mathcal{D} \mid \theta)] - \text{KL}[q_\phi(\theta) \| p(\theta)]
\]

This allows training with **gradient descent**, using reparameterization tricks.

> 🔄 Training involves sampling weights from \( q_\phi(\theta) \) instead of using fixed ones.

---

## 🔍 Inference & Prediction

During inference, predictions are made by marginalizing over the posterior:

\[
p(y \mid x, \mathcal{D}) = \int p(y \mid x, \theta) \, p(\theta \mid \mathcal{D}) \, d\theta
\]

This is approximated by Monte Carlo sampling:
```python
# PyTorch-style pseudocode
preds = [model.sample_weights_and_predict(x) for _ in range(N)]
mean = torch.mean(torch.stack(preds), dim=0)
variance = torch.var(torch.stack(preds), dim=0)
