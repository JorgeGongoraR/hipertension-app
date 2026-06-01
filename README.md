# Aplicación de Predicción de Hipertensión

Este archivo proporciona documentación del proyecto.

## Descripción General

Aplicación web en Python/Streamlit para predecir el riesgo de hipertensión. El usuario ingresa 34 métricas de salud del paciente, que se envían a un endpoint de Azure Machine Learning Service para obtener la inferencia. La interfaz está en español ("Predicción de Hipertensión").

## Comandos de Desarrollo

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar la aplicación
streamlit run app.py
```

El proyecto no cuenta con paso de compilación ni suite de pruebas.

## Arquitectura

La aplicación tiene tres módulos:

- **[app.py](app.py)** — Punto de entrada de Streamlit. Renderiza un formulario con 34 campos de métricas de salud organizados en 4 secciones (General, Laboratorio, Otros, Antropometría), un panel de configuración colapsable (URL, clave API, timeout) y la visualización de resultados.
- **[api.py](api.py)** — Cliente API ligero. Construye los encabezados con token Bearer, empaqueta los datos del paciente en el formato de Azure ML (`{"Inputs": {"WebServiceInput0": [row]}}`), llama al endpoint y extrae `"Scored Labels"` / `"Scored Probabilities"` de la respuesta.
- **[config.py](config.py)** — Valores por defecto centralizados para las 34 métricas del paciente y la URL del endpoint de Azure ML.

**Flujo de datos:**
1. El usuario llena el formulario y lo envía
2. `api.py` empaqueta los datos y hace un POST al endpoint `/score` de Azure ML con autenticación Bearer
3. La respuesta se procesa para obtener la etiqueta de predicción y la probabilidad (mostrada como porcentaje)

## Detalles Clave

- La URL del endpoint de Azure ML y la clave API se configuran en tiempo de ejecución desde la interfaz (no están hardcodeadas); la URL por defecto se define en `config.py`.
- `api.py` usa `raise_for_status()` para errores HTTP y valida la estructura de la respuesta antes de acceder a las claves anidadas.
- El estado de los widgets del formulario se gestiona con el session state integrado de Streamlit, sin librería adicional de gestión de estado.

## Pipelines de Azure ML Designer

Los archivos de definición de pipelines se encuentran en la carpeta [pipelines/Random forest/](pipelines/Random%20forest/).

### pipeline_definition.yaml

Documentación del pipeline de entrenamiento creado en Azure ML Designer.

**Flujo completo con conexiones entre componentes (inputs/outputs de cada step). Parámetros configurados:**

| Componente | Parámetro | Valor |
|---|---|---|
| Split Data | División | 80% entrenamiento / 20% prueba |
| Split Data | Modo | Aleatorio |
| Split Data | Semilla | 0 |
| Clean Missing Data | Sustitución | 0 |
| Clean Missing Data | Columnas | Las 34 columnas específicas |
| Two-Class Decision Forest | Modo | ParameterRange |
| Two-Class Decision Forest | Árboles | 100 |
| Two-Class Decision Forest | Profundidad máxima | 1 - 16 - 64 |
| Tune Hyperparameters | Búsqueda | Random sweep |
| Tune Hyperparameters | Ejecuciones | 5 |
| Tune Hyperparameters | Etiqueta | riesgo_hipertension |
| Tune Hyperparameters | Métrica | Accuracy |
| Score Model | Agregar columnas de puntuación | true |
| Permutation Feature Importance | Métrica | Accuracy |

> **Nota:** Este YAML es de documentación y referencia. Para importarlo en otro workspace habría que recrearlo en el Designer manualmente usando estos valores, ya que el formato nativo del Designer clásico no es importable vía CLI.

### inference_pipeline_definition.yaml

Documentación del pipeline de inferencia en tiempo real creado en Azure ML Designer.

**Flujo del pipeline:**

```text
[WebServiceInput]
      ↓
Enter Data Manually ──→ Apply Transformation ──→ Score Model ──→ [WebServiceOutput]
                               ↑                       ↑
               cleaning_transformation          trained_model
               (registrado, versión 3)       (registrado, versión 3)
```

Este pipeline **no reentrena el modelo** — consume activos registrados generados por el pipeline de entrenamiento.

**Parámetros configurados:**

| Componente | Parámetro | Valor |
| --- | --- | --- |
| Enter Data Manually | Formato | CSV con encabezado |
| Enter Data Manually | Columnas | Las 34 columnas específicas del paciente |
| Apply Transformation | Transformación | cleaning_transformation registrada (versión 3) |
| Score Model | Modelo | trained_model registrado (versión 3) |
| Score Model | Agregar columnas de puntuación | true |

> **Nota:** Este YAML es de documentación y referencia. Para importarlo en otro workspace habría que recrearlo en el Designer manualmente usando estos valores, ya que el formato nativo del Designer clásico no es importable vía CLI.
