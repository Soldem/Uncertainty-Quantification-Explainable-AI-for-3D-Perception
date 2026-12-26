# -*- coding: utf-8 -*-
"""Связь между уверенностью FDT (g) и стабильностью его объяснений:
корреляция Спирмена между g чистого объекта и средним Жаккаром
по зашумлённым копиям (10%). Заодно — доля объектов со сменой
предсказанного класса при шуме."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

from journal_experiment import (RNG_SEED, N_OBJECTS, TEST_FRAC, FEATS, CLASSES,
                                BOUNDS, make_dataset, add_noise, FuzzyRules)


def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


X, y = make_dataset(N_OBJECTS, RNG_SEED)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_FRAC, random_state=RNG_SEED, stratify=y)
feat_std = X_train.std(axis=0)
X_train_noisy = add_noise(X_train, 0.15, feat_std, RNG_SEED + 1)
fdt = FuzzyRules(X_train_noisy, y_train)

g_clean = np.array([fdt.predict_one(x)[1] for x in X_test])
base = [fdt.explain_top3(x)[0] for x in X_test]
pred_clean = np.array([fdt.predict_one(x)[0] for x in X_test])

rng = np.random.default_rng(RNG_SEED + 3)
jac = np.zeros(len(X_test))
flips = np.zeros(len(X_test), dtype=bool)
for level in (0.10,):
    for i, x in enumerate(X_test):
        js, cls_flip = [], False
        for _ in range(3):
            xn = x + rng.normal(0.0, 1.0, x.shape) * (level * feat_std)
            for j2, (lo, hi) in enumerate(BOUNDS):
                xn[j2] = min(max(xn[j2], lo), hi)
            top, _ = fdt.explain_top3(xn)
            js.append(jaccard(base[i], top))
            cls_flip |= (fdt.predict_one(xn)[0] != pred_clean[i])
        jac[i] = np.mean(js)
        flips[i] = cls_flip

rho, p = spearmanr(g_clean, jac)
print(f"Спирмен(g, Жаккар@10%): rho = {rho:.3f}, p = {p:.2e}")
print(f"Доля объектов со сменой класса при 10% шума: {flips.mean():.3f}")
low = g_clean < 0.65
mid = (g_clean >= 0.65) & (g_clean <= 0.9)
high = g_clean > 0.9
for name, m in (("g<0.65", low), ("0.65<=g<=0.9", mid), ("g>0.9", high)):
    print(f"{name:14s} n={m.sum():4d}  средний Жаккар = {jac[m].mean():.3f}")
