# Comparación: SAM vs MobileNetV2 Friend

En este documento comparamos las métricas obtenidas por el modelo oficial unificado S.A.M. (Simple Architecture Model) v1 con la implementación base extraída del notebook experimental del compañero (MobileNetV2 Friend).

Ambos modelos fueron evaluados sobre el **mismo split de validación oficial (64 imágenes)** sin observar datos de Test.

## 1. Métricas de Rendimiento (Validation)

| Métrica | SAM v1 (Promedio Seeds) | MobileNetV2 Friend (Seed 42) | Diferencia |
|---------|------------------------|------------------------------|------------|
| **F1 Macro** | ~0.5725 | 0.3785 | **- 0.1940** |
| **Balanced Accuracy**| ~0.6706 | 0.3869 | **- 0.2837** |
| **Min Recall** | ~0.4682 | 0.0000 (Indigenous) | **- 0.4682** |
| **Accuracy Global**| ~0.6041 | 0.6718 | + 0.0677 |

### Observaciones
1. **Caída drástica en métricas balanceadas:** Mientras que la Accuracy Global parece haber subido ligeramente con MobileNetV2 (0.67 vs 0.60), las métricas penalizadas por el desbalance (**F1 Macro** y **Balanced Accuracy**) colapsaron severamente.
2. **Ignorancia de clases minoritarias:** MobileNetV2 Friend reporta un `min_recall` de **0.0000** para la clase "Indigenous", lo que indica que no es capaz de identificar correctamente ni un solo ejemplo de esa clase en validación. Las predicciones están fuertemente sesgadas hacia la clase mayoritaria ("Mestizos" con un recall de 0.904).
3. **Pérdida de equidad (Fairness):** SAM v1 se diseñó intencionalmente para mantener equidad, sacrificando Accuracy Global si era necesario, para asegurar un Recall mínimo superior a 0.46. La arquitectura importada del compañero optimiza Accuracy pero destruye la equidad del clasificador.

## 2. Diferencias Estructurales de Aislamiento
La implementación original presentaba fugas de información y acceso a Test durante el proceso de modelado, además de calcular los pesos de clase (`class_weights`) de manera global antes del split. En este ambiente aislado y purificado, donde el Validation no aporta información a los pesos de clase, el modelo falla en generalizar hacia las clases pequeñas.

**Conclusión:**
MobileNetV2 Friend se incorpora exitosamente como baseline técnico al repositorio, pero no es apto para reemplazar a SAM v1. La red es incapaz de lidiar con el desbalance intrínseco del dataset bajo las restricciones rigurosas de la evaluación.
