# Rollback del Experimento: MobileNetV2 Friend

Dado que este experimento se ha realizado bajo políticas estrictas de aislamiento:

1. **Ramas Git Aisladas:** Todo el código se desarrolló en la rama `experiment/mobilenetv2-friend-notebook` utilizando un **git worktree** completamente separado del directorio de trabajo principal.
2. **Archivos Restringidos:** Ningún archivo de la WebApp, del modelo SAM v1/v2, ni de los metadatos de los datos (split.csv) ha sido modificado, movido o sobrescrito.
3. **No Interferencia en WebApp:** El modelo no ha sido registrado en el archivo activo `models_registry.json`. Únicamente existe una propuesta inactiva.

### Procedimiento para Retirar el Experimento

Si se decide cancelar o deshacer por completo esta integración, no es necesario ejecutar ningún script destructivo de reversión. El rollback consiste simplemente en:

1. Eliminar el directorio del git worktree si se desea limpiar el disco:
   ```bash
   git worktree remove ../ProyectoIntegradorML-VCP-mobilenet
   ```
2. Borrar la rama experimental en el repositorio local o remoto (opcional):
   ```bash
   git branch -D experiment/mobilenetv2-friend-notebook
   ```

No es necesario restaurar datos ni modelos anteriores porque nunca fueron modificados.
