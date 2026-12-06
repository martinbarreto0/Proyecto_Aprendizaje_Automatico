# Predicción de producción lechera con datos SNIG

Este proyecto completa dos códigos MGAP faltantes en siete tablas SNIG y utiliza cuatro de esas tablas para estimar la producción anual de leche (`Litros`) por perfil productivo. El repositorio publica los datos finales, el código, los resultados de los experimentos y el modelo elegido. Los resultados de test ya están publicados; no hace falta volver a evaluarlo para consultar el proyecto.

## Contenido del repositorio

| Ruta | Contenido |
|---|---|
| [`data/`](data/) | Siete CSV con los códigos MGAP completados y dos columnas de confianza; [`data/metadatos_modelos_finales/`](data/metadatos_modelos_finales/) registra la aplicación por tabla. |
| [`scripts/imputacion_mgap/`](scripts/imputacion_mgap/) | Preparación, comparación y aplicación de los clasificadores MGAP. |
| [`scripts/modelos_produccion_lechera/`](scripts/modelos_produccion_lechera/) | Construcción del dataset, modelos básicos, selección de variables, búsquedas de hiperparámetros y evaluación final. |
| [`reports/`](reports/) | Métricas, predicciones, modelos entrenados y metadatos de los experimentos. |
| [`prototipo/`](prototipo/) | Inferencia con el CatBoost elegido, artefactos preparados y pruebas funcionales. No contiene la aplicación del dashboard. |
| [`diagnostico_datos/`](diagnostico_datos/) | Diagnósticos exploratorios de los datos. |
| [`registro_uso_IA.md`](registro_uso_IA.md) | Declaración y registro del uso de IA. |

Los archivos grandes se descargan mediante Git LFS.

## Dependencia de los datos del proyecto anterior

Los CSV originales de SNIG, ubicados en `data/processed/SNIG` del **proyecto anterior**, no se migraron a este repositorio. Son necesarios **solo para rehacer desde cero la imputación MGAP**. Los scripts buscan esa carpeta como hermana del clon: `../data/processed/SNIG` desde la raíz de este repositorio. Si PAA está en `/app/PAA`, la ruta esperada es `/app/data/processed/SNIG`.

En el servidor institucional coexisten PAA y los datos del proyecto anterior, por lo que allí se puede ejecutar la imputación si esa ruta y las dependencias están disponibles. En un clon aislado, los CSV originales no estarán y la imputación desde cero no podrá ejecutarse. **Para construir el dataset de lechería o usar el modelo ya entrenado no hacen falta esos originales**: se utilizan las tablas finales necesarias incluidas en `data/`.

El aplicador [`aplicar_modelos_finales_MGAP_snig.py`](scripts/imputacion_mgap/evaluacion_final_modelos/aplicar_modelos_finales_MGAP_snig.py) vuelve a generar archivos en `data/`. Si se desea repetir la imputación en el servidor, conviene hacerlo en una copia de trabajo para preservar las tablas finales publicadas.

## Imputación MGAP

Para cada tabla y objetivo se compararon modelos individuales, ajustes de hiperparámetros y ensambles. La elección final se hizo por separado para `EspecializacionMGAPCodigo` y `TipoProduccionMGAPCodigo`, sobre una partición aleatoria común 80/20. Los modelos aplicados y sus métricas F1 macro se consultan en [`resumen_comparacion_final.csv`](scripts/imputacion_mgap/evaluacion_final_modelos/resultados_finales/resumen_comparacion_final.csv); los detalles de cada tabla están en [`data/metadatos_modelos_finales/`](data/metadatos_modelos_finales/). Esa comparación reutiliza datos históricos de desarrollo y no equivale a un test ciego independiente.

El aplicador conservó los códigos observados y completó solo las celdas faltantes de cada objetivo. Agregó `EspecializacionMGAPConfianza` y `TipoProduccionMGAPConfianza`, vacías cuando el código era conocido. Son puntajes del modelo **sin calibración probabilística**; no deben interpretarse como una probabilidad garantizada de acierto.

Las siete tablas finales suman **4.620.729 filas** (no perfiles únicos). Se completaron **2.565.161 valores de cada código MGAP**. Estas cifras provienen de los [metadatos de aplicación](data/metadatos_modelos_finales/).

Para revisar los modelos MGAP sin volver a entrenarlos, se pueden consultar las métricas de las siete tablas en [`resultados_finales/`](scripts/imputacion_mgap/evaluacion_final_modelos/resultados_finales/) y el resumen enlazado arriba. El [evaluador final](scripts/imputacion_mgap/evaluacion_final_modelos/evaluar_modelos_finales.py) usa los CSV originales del proyecto anterior y se detiene si ya existe el archivo de métricas de una tabla, para evitar repetir esa evaluación. Una nueva ejecución requiere una copia de trabajo independiente en el servidor.

## Dataset y modelos de producción lechera

[`construir_dataset()`](scripts/modelos_produccion_lechera/basicos/datos_lecheria.py) lee `DatosProduccionLeche`, `DatosAnimales`, `DatosAnimalesDetallados` y `DatosGenerales`. Filtra los perfiles lecheros y, donde corresponde, los bovinos de leche; suma litros y existencias por ocho claves de perfil y ejercicio, transforma las siete categorías animales en columnas, une las cuatro tablas y calcula la carga ganadera. Conserva filas con `Litros > 0`. Las otras tres tablas MGAP no entran directamente en esta regresión. Los códigos MGAP se usan para **filtrar**, no como predictores; las confianzas tampoco son entradas del modelo.

El dataset resultante tiene **16.204 filas y 21 columnas** para 2016–2025: ocho claves, doce medidas numéricas y `Litros`. Los modelos completos usan 16 predictores (cuatro categóricos y doce numéricos). [`dividir_dataset()`](scripts/modelos_produccion_lechera/basicos/datos_lecheria.py) mezcla los registros mediante `train_test_split` y conserva **11.342** para entrenamiento, **2.431** para validación y **2.431** para test (70/15/15). La partición no separa años.

Se compararon en **validación** 13 variantes: mediana, Ridge, Random Forest y CatBoost en versiones básicas, con selección de variables o con búsqueda exhaustiva de hiperparámetros según el caso. Ridge usa codificación one-hot y normalización de numéricas; Random Forest usa one-hot pero no normalización; CatBoost maneja las categorías y faltantes numéricos sin esas transformaciones. Los CSV de resultados están en [`reports/modelos_basicos/`](reports/modelos_basicos/), [`reports/modelos_seleccion_variables/`](reports/modelos_seleccion_variables/), [`reports/hiperparametros_modelos_basicos/`](reports/hiperparametros_modelos_basicos/) y [`reports/modelos_catboost/`](reports/modelos_catboost/).

El equipo eligió **CatBoost básico con las 12 variables numéricas seleccionadas**, guardado en [`modelo_top_12.cbm`](reports/modelos_catboost/seleccion_variables/modelo_top_12.cbm). Sus entradas y orden están en [`variables_top_12.csv`](reports/modelos_catboost/seleccion_variables/variables_top_12.csv). Este modelo no es el CatBoost top 12 ajustado mediante grid search; tampoco necesita one-hot ni normalización. Aunque el Random Forest ajustado obtuvo menor MAE en validación, el CatBoost elegido redujo el RMSE y el tamaño del artefacto. Frente al CatBoost completo básico, aumentó ligeramente el MAE y redujo el RMSE.

| Partición del CatBoost elegido | Filas | MAE (litros) | RMSE (litros) | R² | WAPE |
|---|---:|---:|---:|---:|---:|
| Validación | 2.431 | 250.079,99 | 575.768,85 | 0,97583 | 21,9606 % |
| Test final | 2.431 | 310.103,50 | 2.103.442,54 | 0,83542 | 22,8453 % |

Fuentes: [`metricas_top_12.csv`](reports/modelos_catboost/seleccion_variables/metricas_top_12.csv), [`metricas_test.csv`](reports/modelos_catboost/evaluacion_final_test/metricas_test.csv) y [`predicciones_test.csv`](reports/modelos_catboost/evaluacion_final_test/predicciones_test.csv). **Solo el modelo elegido fue evaluado en test**. Unos pocos errores extremos elevan mucho el RMSE de test; las métricas deben leerse conjuntamente.

## Preparar un clon para las pruebas

Se necesita Python, Git LFS y espacio para descargar los artefactos grandes. En PowerShell, desde la carpeta donde se quiera crear el clon:

```powershell
git lfs install
git clone https://github.com/martinbarreto0/Proyecto_Aprendizaje_Automatico.git
Set-Location Proyecto_Aprendizaje_Automatico
git lfs pull
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r scripts/imputacion_mgap/requirements_ml.txt
.\.venv\Scripts\python.exe -m pip install pytest
```

El archivo [`scripts/imputacion_mgap/requirements_ml.txt`](scripts/imputacion_mgap/requirements_ml.txt) existe en este repositorio e incluye NumPy, pandas, scikit-learn y CatBoost. No se necesita una carpeta `scripts/modelos_produccion_lechera/catboost/` para instalar dependencias.

## Cómo probar los modelos

### Comprobar el modelo publicado sin reentrenar

Desde la raíz del clon, ejecutar las pruebas funcionales del pipeline de inferencia:

```powershell
.\.venv\Scripts\python.exe -m pytest prototipo/tests -q
```

Estas pruebas cargan el CatBoost publicado, revisan el esquema de entrada y las predicciones, y comparan la inferencia de validación con las salidas guardadas. El [dataset del prototipo](prototipo/artefactos/dataset_prototipo.csv) contiene entrenamiento y validación (13.773 filas); no incorpora las 2.431 filas de test. Para consultar los resultados finales de test se leen los CSV publicados en [`reports/modelos_catboost/evaluacion_final_test/`](reports/modelos_catboost/evaluacion_final_test/).

### Repetir entrenamientos de validación (opcional)

Los siguientes comandos reconstruyen el mismo dataset y la partición 70/15/15. Cada script entrena con las 11.342 filas de entrenamiento y mide sobre las 2.431 de validación; **no evalúa test**. Ejecutarlos en un clon de trabajo separado, porque reemplazan los modelos, las métricas y las predicciones correspondientes dentro de `reports/`.

```powershell
.\.venv\Scripts\python.exe scripts/modelos_produccion_lechera/basicos/modelo_mediana.py
.\.venv\Scripts\python.exe scripts/modelos_produccion_lechera/basicos/modelo_ridge.py
.\.venv\Scripts\python.exe scripts/modelos_produccion_lechera/basicos/modelo_random_forest.py
.\.venv\Scripts\python.exe scripts/modelos_produccion_lechera/basicos/modelo_catboost_basico.py
.\.venv\Scripts\python.exe scripts/modelos_produccion_lechera/seleccion_variables/modelo_catboost_seleccion.py
```

Las búsquedas de hiperparámetros y sus salidas publicadas están en [`scripts/modelos_produccion_lechera/hiperparametros_modelos_basicos/`](scripts/modelos_produccion_lechera/hiperparametros_modelos_basicos/) y [`reports/`](reports/). No forman parte de la prueba rápida: vuelven a entrenar muchas configuraciones y pueden reemplazar resultados locales.

El script [`evaluar_test_top_12.py`](scripts/modelos_produccion_lechera/evaluacion_final_test/evaluar_test_top_12.py), sin `--ejecutar-test`, solo intenta reproducir validación y comprobar seis huellas SHA-256; con esa bandera intentaría abrir el test. **No se debe usar la bandera para consultar resultados**, pues el test final ya fue evaluado y publicado. Las huellas comparan bytes exactos: Git puede convertir finales de línea al clonar y hacer que el control falle aunque los CSV tengan las mismas filas. En la versión publicada, tres CSV de datos requieren LF y `variables_top_12.csv` requiere CRLF para coincidir con esas huellas. Por eso, la prueba funcional anterior y los resultados publicados son la vía recomendada en un clon nuevo hasta corregir esa sensibilidad del verificador.

## Dashboard institucional

El dashboard **se utiliza únicamente en el servidor institucional**. Depende de datos, servicios y archivos de interfaz del proyecto anterior que no se migraron a este repositorio. Por ese motivo, un clon de PAA por sí solo no contiene una aplicación Streamlit para levantar localmente ni se presenta aquí un comando local de inicio del dashboard.

La carpeta [`prototipo/`](prototipo/) sí incluye el modelo y el código de inferencia necesarios para probar predicciones por separado. En el servidor, [`prototipo/verificar_servidor.py`](prototipo/verificar_servidor.py) permite comprobar si el entorno y la integración del dashboard tienen los componentes esperados; **verifica, no inicia el dashboard**. Su resultado depende del estado efectivo del servidor.
