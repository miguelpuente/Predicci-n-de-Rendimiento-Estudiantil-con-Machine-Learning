# Importación de librerías necesarias
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Cargar el dataset
df = pd.read_csv("archive/StudentPerformanceFactors.csv")

# Crear una copia del DataFrame original para el preprocesamiento
df_ml = df.copy()

# Verificar si hay valores faltantes por columna
missing_values = df_ml.isnull().sum()

# Identificar las columnas categóricas (tipo 'object')
categorical_cols = df_ml.select_dtypes(include=['object']).columns

# Inicializar codificador de etiquetas
le = LabelEncoder()

# Codificar todas las columnas categóricas en valores numéricos
for col in categorical_cols:
    df_ml[col] = le.fit_transform(df_ml[col])

# Separar las variables independientes (X) de la variable objetivo (y)
X = df_ml.drop(columns=['Exam_Score'])  # Todas menos la que queremos predecir
y = df_ml['Exam_Score']                 # Columna objetivo

# Dividir el conjunto de datos en entrenamiento (70%) y prueba (30%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Inicializar el modelo de regresión lineal
model = LinearRegression()

# Entrenar el modelo con los datos de entrenamiento
model.fit(X_train, y_train)

# Realizar predicciones sobre el conjunto de prueba
y_pred = model.predict(X_test)

# Calcular métricas de evaluación
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Mostrar resultados
print("Evaluación del modelo:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Coeficiente de determinación (R²): {r2:.2f}")

# ----------------------------------------------------------
# Prueba con un nuevo estudiante
# ----------------------------------------------------------

print("\nEjemplo de prueba con nuevo estudiante:")

# Crear un nuevo registro con datos reales en formato original
nuevo_estudiante = pd.DataFrame([{
    'Hours_Studied': 25,
    'Attendance': 90,
    'Parental_Involvement': 'High',
    'Access_to_Resources': 'Medium',
    'Extracurricular_Activities': 'Yes',
    'Sleep_Hours': 7,
    'Previous_Scores': 88,
    'Motivation_Level': 'High',
    'Internet_Access': 'Yes',
    'Tutoring_Sessions': 2,
    'Family_Income': 'High',
    'Teacher_Quality': 'High',
    'School_Type': 'Private',
    'Peer_Influence': 'Positive',
    'Physical_Activity': 4,
    'Learning_Disabilities': 'No',
    'Parental_Education_Level': 'Postgraduate',
    'Distance_from_Home': 'Moderate',
    'Gender': 'Female'
}])

# Aplicar codificación a los campos categóricos del nuevo dato
for col in nuevo_estudiante:
    if nuevo_estudiante[col].dtype == 'object':
        le.fit(df[col])  # Ajustar con los valores del dataset original
        nuevo_estudiante[col] = le.transform(nuevo_estudiante[col])

# Realizar la predicción
pred = model.predict(nuevo_estudiante)

# Mostrar resultado
print(f'Predicción del Exam_Score: {round(pred[0], 2)}')
