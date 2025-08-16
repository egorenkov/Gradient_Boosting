# **Ручная реализация градиентного бустинга для классификации и регрессии**

##  **Общее описание**
Это **ручная реализация** градиентного бустинга для:
- **Бинарной классификации** (оптимизация логистической потери)
- **Регрессии** (оптимизация MSE)

Поддерживает ключевые функции современных бустинговых алгоритмов:
- Ранняя остановка  
- Стохастический бустинг (subsampling)  
- Регуляризация через learning rate  

---

##  **Сравнение задач**

| Характеристика       | Классификация                          | Регрессия                     |
|----------------------|----------------------------------------|-------------------------------|
| **Функция потерь**   | Логистическая (LogLoss)                | MSE (L2)                      |
| **Выход модели**     | Вероятность класса 1 (`sigmoid`)       | Вещественное число            |
| **Остатки**          | `y - σ(f(x))`                          | `y - f(x)`                    |
| **Базовые деревья**  | `DecisionTreeClassifier`               | `DecisionTreeRegressor`        |

---

##  **Основные параметры**

```python
GradientBoosting(
    task_type='classification',  # или 'regression'
    n_estimators=100,           # число деревьев
    learning_rate=0.1,          # шаг обучения
    max_depth=3,                # глубина деревьев
    subsample=1.0,              # доля данных для обучения каждого дерева
    early_stopping_rounds=None  # ранняя остановка
)
```

### **Key Features**  
| Feature                  | Description                                                                 |
|--------------------------|-----------------------------------------------------------------------------|
| **Logistic Loss**        | Optimizes binary cross-entropy using gradient boosting.                     |
| **Decision Tree Weak Learners** | Each iteration fits a tree on the residuals (negative gradients).         |
| **Learning Rate (`η`)**  | Shrinks the contribution of each tree to prevent overfitting.               |
| **Subsampling**          | Randomly selects a fraction of data for each tree (`subsample < 1.0`).     |
| **Early Stopping**       | Stops training if validation loss doesn’t improve for `early_stopping_rounds`. |


---

## 🧮 **Математические основы**

### **Классификация**
1. **Функция потерь**:
   \[
   L(y, p) = -y\log(p) - (1-y)\log(1-p)
   \]
2. **Градиент**:
   \[
   \nabla L = \sigma(f(x)) - y
   \]
3. **Антиградиент (остатки)**:
   \[
   r = y - \sigma(f(x))
   \]

### **Регрессия**
1. **Функция потерь (MSE)**:
   \[
   L(y, f(x)) = \frac{1}{2}(y - f(x))^2
   \]
2. **Градиент**:
   \[
   \nabla L = f(x) - y
   \]
3. **Антиградиент (остатки)**:
   \[
   r = y - f(x)
   \]

---

##  **Пример использования**

### **Классификация**
```python
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=1000)
model = GradientBoosting(task_type='classification')
model.fit(X, y)
proba = model.predict_proba(X)  # Вероятности класса 1
```

### **Регрессия**
```python
from sklearn.datasets import make_regression

X, y = make_regression(n_samples=1000)
model = GradientBoosting(task_type='regression')
model.fit(X, y)
predictions = model.predict(X)  # Вещественные значения
```

---

##  **Советы по настройке**

1. **Скорость обучения**:
   - Чем меньше `learning_rate`, тем больше `n_estimators` нужно
   - Типичные значения: `0.01–0.3`

2. **Глубина деревьев**:
   - Обычно `max_depth=3–6`
   - Большая глубина → риск переобучения

3. **Ранняя остановка**:
   ```python
   model.fit(
       X_train, y_train,
       X_val=X_val, y_val=y_val,
       early_stopping_rounds=10
   )
   ```

---

** Важно**: Для продакшена рекомендуются готовые библиотеки (XGBoost, CatBoost, LightGBM). Эта реализация предназначена для обучения!
