# -*- coding: utf-8 -*-
"""
Эксперимент для журнальной статьи МИСиС (UQ + XAI + нечёткое дерево).
Постановка из статьи: 2 класса («Растительность», «Дорога»), 4 признака,
M=1000, разбиение 70/30, шум 15% в обучении, шум теста 5/10/15/20%,
стабильность = индекс Жаккара по топ-3 признакам, скорость = мс на объяснение.
FDT: гауссовы функции принадлежности по каждому классу, свёртка правил — min,
объяснение аналитическое (разница лог-принадлежностей конкурирующих классов).
Результат сохраняется в journal_results.json.
"""
import json
import math
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

RNG_SEED = 2026
N_OBJECTS = 1000
TEST_FRAC = 0.30
TRAIN_NOISE = 0.15
NOISE_LEVELS = [0.05, 0.10, 0.15, 0.20]
N_COPIES = 3
TOP_K = 3

FEATS = ["density", "smoothness", "height", "normal_var"]
CLASSES = ["растительность", "дорога"]

# (mean, std) по каждому признаку для каждого класса.
# Классы частично перекрываются по f1/f2 — между «дорогой» и «растительностью»
# есть переходная зона, как и заявлено в статье.
SPEC = {
    "растительность": [(36.0, 14.0), (0.32, 0.13), (0.90, 0.50), (0.38, 0.15)],
    "дорога":         [(66.0, 14.0), (0.68, 0.13), (0.25, 0.15), (0.15, 0.09)],
}
BOUNDS = [(0.0, 100.0), (0.0, 1.0), (0.0, 3.0), (0.0, 1.0)]


def make_dataset(n_total, seed):
    rng = np.random.default_rng(seed)
    per_class = n_total // len(SPEC)
    X_parts, y_parts = [], []
    for ci, cname in enumerate(CLASSES):
        cols = [rng.normal(m, s, per_class) for (m, s) in SPEC[cname]]
        X_parts.append(np.column_stack(cols))
        y_parts.append(np.full(per_class, ci))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def add_noise(X, frac, feat_std, seed):
    rng = np.random.default_rng(seed)
    Xn = X + rng.normal(0.0, 1.0, X.shape) * (frac * feat_std)
    for j, (lo, hi) in enumerate(BOUNDS):
        Xn[:, j] = np.clip(Xn[:, j], lo, hi)
    return Xn


class FuzzyRules:
    """Нечёткий классификатор: гауссова принадлежность по каждому признаку,
    сила правила = min по признакам. Объяснение = ранжирование признаков по
    модулю разницы лог-принадлежностей конкурирующих классов (аналитически)."""

    def __init__(self, X_train, y_train):
        self.means, self.stds = [], []
        for ci in range(len(CLASSES)):
            Xc = X_train[y_train == ci]
            self.means.append(Xc.mean(axis=0))
            self.stds.append(Xc.std(axis=0) + 1e-9)

    def membership(self, x):
        return [
            [float(np.exp(-0.5 * ((x[j] - self.means[c][j]) / self.stds[c][j]) ** 2))
             for j in range(len(FEATS))]
            for c in range(len(CLASSES))
        ]

    def predict_one(self, x):
        """Возвращает (класс, относительная уверенность). Уверенность —
        нормированная сила правила-победителя: g = mu_pred / (mu_pred + mu_rival).
        Для двух классов g лежит в [0.5, 1] и показывает, насколько победитель
        сильнее конкурента; при равных силах g = 0.5."""
        mu = self.membership(x)
        firing = [min(m) for m in mu]
        pred = int(np.argmax(firing))
        rival = 1 - pred
        g = firing[pred] / (firing[pred] + firing[rival] + 1e-15)
        return pred, float(g)

    def explain_top3(self, x):
        mu = self.membership(x)
        log_mu = [[math.log(m + 1e-12) for m in row] for row in mu]
        scores = [sum(row) for row in log_mu]
        order = sorted(range(len(CLASSES)), key=lambda c: -scores[c])
        pred, rival = order[0], order[1]
        d = [log_mu[pred][j] - log_mu[rival][j] for j in range(len(FEATS))]
        idx = sorted(range(len(FEATS)), key=lambda j: (-abs(d[j]), j))
        return idx[:TOP_K], float(np.exp(scores[pred]))


def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def main():
    X, y = make_dataset(N_OBJECTS, RNG_SEED)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_FRAC, random_state=RNG_SEED, stratify=y)

    feat_std = X_train.std(axis=0)
    X_train_noisy = add_noise(X_train, TRAIN_NOISE, feat_std, RNG_SEED + 1)

    rf = RandomForestClassifier(n_estimators=100, random_state=RNG_SEED)
    rf.fit(X_train_noisy, y_train)

    fdt = FuzzyRules(X_train_noisy, y_train)

    results = {"accuracy": {}}
    X_test_noisy = add_noise(X_test, 0.10, feat_std, RNG_SEED + 2)
    results["accuracy"]["RF_clean"] = round(float(accuracy_score(y_test, rf.predict(X_test))), 3)
    results["accuracy"]["RF_noisy10"] = round(float(accuracy_score(y_test, rf.predict(X_test_noisy))), 3)
    fdt_pred_clean = [fdt.predict_one(x)[0] for x in X_test]
    fdt_pred_noisy = [fdt.predict_one(x)[0] for x in X_test_noisy]
    results["accuracy"]["FDT_clean"] = round(float(accuracy_score(y_test, fdt_pred_clean)), 3)
    results["accuracy"]["FDT_noisy10"] = round(float(accuracy_score(y_test, fdt_pred_noisy)), 3)

    # распределение уверенности FDT по порогам (подбираются эмпирически,
    # поэтому сохраняем и квантили, чтобы выбрать пороги по данным)
    conf = np.array([fdt.predict_one(x)[1] for x in X_test])
    results["fdt_confidence_share"] = {
        "low_lt065": round(float((conf < 0.65).mean()), 3),
        "mid_065_09": round(float(((conf >= 0.65) & (conf <= 0.9)).mean()), 3),
        "high_gt09": round(float((conf > 0.9).mean()), 3),
        "q10": round(float(np.quantile(conf, 0.10)), 3),
        "q25": round(float(np.quantile(conf, 0.25)), 3),
        "q50": round(float(np.quantile(conf, 0.50)), 3),
        "q75": round(float(np.quantile(conf, 0.75)), 3),
    }

    # пример объекта из переходной зоны для раздела «Пример работы метода»
    example = None
    for xi, x in enumerate(X_test):
        pred, g = fdt.predict_one(x)
        if 0.60 <= g <= 0.78:
            example = {
                "x": [round(float(v), 2) for v in x],
                "prediction": CLASSES[pred],
                "g": round(g, 2),
                "mu": [[round(m, 2) for m in row] for row in fdt.membership(x)],
                "firing": [round(float(min(row)), 3) for row in fdt.membership(x)],
                "class_means": [[round(float(v), 2) for v in row] for row in fdt.means],
                "class_stds": [[round(float(v), 2) for v in row] for row in fdt.stds],
            }
            break
    results["example"] = example

    from lime.lime_tabular import LimeTabularExplainer
    import shap

    lime_counter = [RNG_SEED]

    def lime_top3(x):
        lime_counter[0] += 1
        explainer = LimeTabularExplainer(
            X_train_noisy, feature_names=FEATS, class_names=CLASSES,
            mode="classification", discretize_continuous=False,
            random_state=lime_counter[0])
        pred = int(rf.predict(x.reshape(1, -1))[0])
        exp = explainer.explain_instance(
            x, rf.predict_proba, labels=(pred,), num_features=len(FEATS),
            num_samples=500)
        pairs = sorted(exp.local_exp[pred], key=lambda t: -abs(t[1]))
        return [j for j, _ in pairs[:TOP_K]]

    shap_explainer = shap.TreeExplainer(rf)

    def shap_top3(x):
        sv = shap_explainer.shap_values(x.reshape(1, -1))
        pred = int(rf.predict(x.reshape(1, -1))[0])
        if isinstance(sv, list):
            vals = np.asarray(sv[pred])[0]
        else:
            sv = np.asarray(sv)
            vals = sv[0, :, pred] if sv.ndim == 3 else sv[0]
        order = np.argsort(-np.abs(vals))
        return [int(j) for j in order[:TOP_K]]

    explainers = {"LIME": lime_top3, "SHAP": shap_top3, "FDT": fdt.explain_top3}

    X_e = X_test
    n_e = len(X_e)
    for name, fn in explainers.items():
        t0 = time.perf_counter()
        base = []
        for x in X_e:
            r = fn(x)
            base.append(r[0] if name == "FDT" else r)
        elapsed = (time.perf_counter() - t0) / n_e * 1000.0

        rng = np.random.default_rng(RNG_SEED + 3)
        stab = {}
        for level in NOISE_LEVELS:
            js = []
            for i, x in enumerate(X_e):
                for k in range(N_COPIES):
                    xn = x + rng.normal(0.0, 1.0, x.shape) * (level * feat_std)
                    for j2, (lo, hi) in enumerate(BOUNDS):
                        xn[j2] = min(max(xn[j2], lo), hi)
                    r = fn(xn)
                    top = r[0] if name == "FDT" else r
                    js.append(jaccard(base[i], top))
            stab[f"{int(level*100)}%"] = round(float(np.mean(js)), 3)

        results[name] = {
            "time_ms": round(elapsed, 4),
            "stability_by_noise": stab,
        }
        print(f"{name}: время {elapsed:.3f} мс/объект, стабильность {stab}")

    results["config"] = {
        "n_objects": N_OBJECTS, "test_frac": TEST_FRAC, "n_test": n_e,
        "n_copies": N_COPIES, "train_noise": TRAIN_NOISE,
        "noise_levels": NOISE_LEVELS, "top_k": TOP_K,
        "lime_num_samples": 500, "rf_trees": 100, "seed": RNG_SEED,
        "fdt_rule": "min",
    }

    with open("/home/z/my-project/scripts/journal_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("Точность:", json.dumps(results["accuracy"], ensure_ascii=False))
    print("Доли уверенности FDT:", json.dumps(results["fdt_confidence_share"], ensure_ascii=False))
    print("Конфиг:", json.dumps(results["config"], ensure_ascii=False))


if __name__ == "__main__":
    main()
