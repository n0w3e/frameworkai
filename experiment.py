import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error, root_mean_squared_error
from models import Neighbors, Linear, Tree, Forest, Boost


def data(cls):
    path, sep = ("data/banknote.csv", ",") if cls else ("data/airfoil.tsv", "\t")
    values = pd.read_csv(path, sep=sep, header=None).drop_duplicates().to_numpy()
    X, y = values[:, :-1], values[:, -1]
    return train_test_split(X, y, random_state=42, test_size=.2, stratify=y if cls else None)


options = {1: [5, 3, 9], 2: [1, 2, 3], 3: [3, 5, 9], 4: [3, 6, 10], 5: [2, 3, 4]}


def predict(lab, cls, custom, config, train, y, test):
    value, scale = config
    if lab == 2 and value > 1:
        poly = PolynomialFeatures(value, include_bias=False)
        train, test = poly.fit_transform(train), poly.transform(test)
    if scale:
        scaler = StandardScaler()
        train, test = scaler.fit_transform(train), scaler.transform(test)
    if custom:
        model = {1: lambda: Neighbors(cls, value), 2: lambda: Linear(cls),
                 3: lambda: Tree(value), 4: lambda: Forest(value, cls),
                 5: lambda: Boost(value, cls)}[lab]()
    elif lab == 1:
        model = (KNeighborsClassifier if cls else KNeighborsRegressor)(value)
    elif lab == 2:
        model = LogisticRegression(max_iter=2000) if cls else LinearRegression()
    elif lab == 3:
        model = (DecisionTreeClassifier if cls else DecisionTreeRegressor)(max_depth=value, random_state=42)
    elif lab == 4:
        model = (RandomForestClassifier if cls else RandomForestRegressor)(
            n_estimators=25, max_depth=value, max_features="sqrt", random_state=42)
    else:
        model = (GradientBoostingClassifier if cls else GradientBoostingRegressor)(
            n_estimators=50, max_depth=value, random_state=42)
    pred = model.fit(train, y).predict(test)
    return (pred > .5).astype(int) if cls else pred


def metrics(cls, y, pred):
    if cls:
        return {"F1 macro": f1_score(y, pred, average="macro"), "Accuracy": accuracy_score(y, pred)}
    return {"MAE": mean_absolute_error(y, pred), "RMSE": root_mean_squared_error(y, pred)}


def evaluate(lab):
    trials, scores = [], []
    for cls, task in [(True, "Банкноты"), (False, "Шум")]:
        train, test, y, target = data(cls)
        base = options[lab][0], False
        configs = [base] + [(v, lab in (1, 2)) for v in options[lab]]
        folds = (StratifiedKFold if cls else KFold)(3, shuffle=True, random_state=42)
        ranking = {}
        for config in dict.fromkeys(configs):
            values = []
            for fit, val in folds.split(train, y):
                pred = predict(lab, cls, False, config, train[fit], y[fit], train[val])
                values.append(next(iter(metrics(cls, y[val], pred).values())))
            ranking[config] = np.mean(values)
            trials.append([task, *config, ranking[config]])
        best = (max if cls else min)(ranking, key=ranking.get)
        for custom, impl in [(False, "sklearn"), (True, "своя")]:
            for config, stage in [(base, "база"), (best, "после подбора")]:
                pred = predict(lab, cls, custom, config, train, y, test)
                scores.append(dict(Работа=lab, Задача=task, Реализация=impl, Этап=stage,
                                   Параметр=config[0], Масштаб=config[1], **metrics(cls, target, pred)))
    return pd.DataFrame(trials, columns=["Задача","Параметр","Масштаб","CV"]), pd.DataFrame(scores)

