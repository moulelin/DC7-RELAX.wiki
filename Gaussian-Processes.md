# 🔹 Gaussian Processes (GPs)

Gaussian Processes (GPs) are a class of non-parametric models that define a **distribution over functions**. They are widely used in Bayesian machine learning for **regression**, **classification**, and **uncertainty quantification**.

---

## 🧠 Motivation

Traditional models like neural networks learn a fixed function. But in many real-world scenarios, we want to capture **uncertainty** in our predictions:

- Noisy observations  
- Limited data  
- Need for confidence estimates

**GPs answer: _How uncertain is the model about this prediction?_**

---

## 📐 Definition

A Gaussian Process is defined as:

$$
f(x) \sim \mathcal{GP}(m(x), k(x, x'))
$$

Where:
- $m(x)$ is the **mean function**, usually set to 0
- $k(x, x')$ is the **covariance kernel** that defines function smoothness and structure

---

## ✏️ Common Kernel Functions

- **Radial Basis Function (RBF)**:
  $$
  k(x, x') = \exp\left( -\frac{\|x - x'\|^2}{2\ell^2} \right)
  $$

- **Matern kernel** (more flexible than RBF):
  $$
  k(x, x') = \frac{2^{1 - \nu}}{\Gamma(\nu)} \left( \frac{\sqrt{2\nu} \|x - x'\|}{\ell} \right)^\nu K_\nu \left( \frac{\sqrt{2\nu} \|x - x'\|}{\ell} \right)
  $$

---

## 🔍 Posterior Prediction

Given data $\mathcal{D} = \{ (x_i, y_i) \}$ and a test point $x_*$, the GP posterior is:

$$
f_* \mid X, y, x_* \sim \mathcal{N}(\mu_*, \Sigma_*)
$$

With:

- Predictive mean:
  $$
  \mu_* = K(x_*, X) [K(X, X) + \sigma^2 I]^{-1} y
  $$

- Predictive variance:
  $$
  \Sigma_* = K(x_*, x_*) - K(x_*, X)[K(X, X) + \sigma^2 I]^{-1} K(X, x_*)
  $$

---

## 📈 Visualization

**GP Prior vs Posterior**

> 🖼️ Image: `images/gp_prior_posterior.png`  
> *(Place this image in the `images/` folder of your repo)*

- **Left**: Samples from the prior (before seeing any data)  
- **Right**: Posterior distribution after conditioning on training data

```
![GP Prior vs Posterior](images/gp_prior_posterior.png)
```

---

## 🔧 Features of GPs

✅ Captures uncertainty  
✅ Works well with small datasets  
✅ Flexible through kernel choice  
✅ Has closed-form inference (for regression)

---

## 🧭 Limitations

- ❗ Computationally expensive: $\mathcal{O}(N^3)$ time and $\mathcal{O}(N^2)$ memory
- ❗ Not scalable to large datasets without approximation (e.g. sparse GPs)

---

## 📚 References

- Rasmussen & Williams, *Gaussian Processes for Machine Learning (GPML)*
- [https://distill.pub/2019/visual-exploration-gaussian-processes/](https://distill.pub/2019/visual-exploration-gaussian-processes/)
- [https://gpytorch.ai](https://gpytorch.ai)

---
