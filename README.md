
# 🎓 Predicción de Rendimiento Estudiantil con Machine Learning

Este proyecto implementa un modelo de Machine Learning para **predecir el puntaje de examen (Exam_Score)** de estudiantes, usando datos como horas de estudio, nivel de motivación, acceso a recursos, calidad docente, entre otros.

---

## 📁 Dataset utilizado

El conjunto de datos `StudentPerformanceFactors.csv` contiene información sobre distintos factores que influyen en el rendimiento académico de estudiantes. Algunas variables incluyen:

- `Hours_Studied`: Horas de estudio semanales
- `Attendance`: Porcentaje de asistencia
- `Parental_Involvement`: Participación de los padres
- `Access_to_Resources`: Acceso a materiales educativos
- `Motivation_Level`: Nivel de motivación del estudiante
- `Internet_Access`, `Family_Income`, `School_Type`, `Gender`, etc.
- `Exam_Score`: Puntaje del examen final (variable objetivo)

---

## 🧠 Objetivo

Construir un **modelo supervisado de regresión** que prediga el `Exam_Score` a partir de las demás variables.

---

## 🛠 Tecnologías utilizadas

- Python 3.x
- Pandas
- Scikit-learn
- LabelEncoder (para codificar variables categóricas)
- Regresión lineal

---

## ⚙️ Cómo ejecutarlo

1. Clona este repositorio o descarga los archivos.
2. Asegúrate de tener instalado Python 3 y las siguientes librerías:

```bash
pip install pandas scikit-learn
```

3. Ejecuta el archivo `.py` con el siguiente comando:

```bash
python modelo_estudiante.py
```

4. El script:
   - Entrena un modelo de regresión lineal
   - Evalúa su rendimiento (MSE y R²)
   - Realiza una predicción de ejemplo para un nuevo estudiante

---

## 🔍 Ejemplo de predicción

El script incluye un ejemplo donde se predice el `Exam_Score` de un estudiante con las siguientes características:

```python
{
  'Hours_Studied': 25,
  'Attendance': 90,
  'Parental_Involvement': 'High',
  'Access_to_Resources': 'Medium',
  ...
  'Gender': 'Female'
}
```

> El modelo transforma las variables categóricas en numéricas y realiza una predicción sobre el puntaje del examen.

---

## 📈 Resultados esperados

Al entrenar el modelo, se imprime en consola:

- **MSE (Mean Squared Error)**: Error medio cuadrático
- **R² (Coeficiente de determinación)**: Qué tan bien explica el modelo la variabilidad del puntaje

Y finalmente, se muestra:

```
Predicción del Exam_Score: 74.33
```

---

## 👨‍🏫 Autor

Proyecto elaborado por **Miguel Puente** para fines educativos, como parte de una clase de introducción al Machine Learning con Python.

---

## ✅ Licencia

Este proyecto está disponible para uso educativo bajo la licencia MIT.
