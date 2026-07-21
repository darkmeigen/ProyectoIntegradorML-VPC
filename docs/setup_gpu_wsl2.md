# Guía de Configuración: TensorFlow con soporte GPU en WSL2

Para ejecutar el módulo CNN con aceleración por GPU (NVIDIA) en Windows, el estándar actual oficial recomendado por TensorFlow (a partir de la versión 2.11) es utilizar **Windows Subsystem for Linux (WSL2)**.

Sigue estos pasos cuidadosamente para habilitar el entorno:

## 1. Instalación y Verificación de WSL2
1. Abre PowerShell o tu terminal en Windows como Administrador.
2. Asegúrate de que WSL2 esté instalado y actualizado (por defecto Ubuntu):
   ```bash
   wsl --install -d Ubuntu
   ```
3. Reinicia tu equipo si WSL2 te lo solicita.
4. Entra a tu entorno Linux escribiendo `wsl` en tu terminal.

## 2. Verificación de GPU y Drivers
Dentro de tu terminal WSL2 (Ubuntu), verifica que el sistema reconozca tu tarjeta gráfica NVIDIA:
```bash
nvidia-smi
```
*Si este comando muestra la tabla de tu GPU con la versión de CUDA, la conexión gráfica entre Windows y WSL2 funciona correctamente.*

## 3. Preparación del Entorno Python
TensorFlow no es compatible con versiones demasiado recientes como Python 3.14. Debes usar **Python 3.11 o 3.12**.
Dentro de WSL2 (Ubuntu):
```bash
sudo apt update
sudo apt install python3.11 python3.11-venv python3-pip
```

## 4. Navegación al Repositorio
En WSL2, tus discos de Windows se montan automáticamente en `/mnt/`. 
Navega a la ruta de tu proyecto. Por ejemplo:
```bash
cd /mnt/c/Users/juanf/OneDrive/Desktop/ProyectoIntegradorML-VCP
```

## 5. Creación del Entorno Virtual y Dependencias
Crea y activa el entorno virtual:
```bash
python3.11 -m venv venv_wsl
source venv_wsl/bin/activate
```

Instala las librerías base del proyecto (pandas, scikit-image, opencv, etc.):
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Instalación de TensorFlow GPU
Instala la versión oficial empaquetada con soporte CUDA directo:
```bash
pip install "tensorflow[and-cuda]"
```

## 7. Ejecución de la Verificación
Finalmente, ejecuta el script de validación que detectará y reportará tu GPU:
```bash
python src/machine/cnn/check_gpu.py
```

*Por favor, entrega la salida de consola de este comando para documentar el hardware real que usará el modelo en `docs/CNN.txt` y proceder a la configuración del entrenamiento (Fase CNN-2).*
