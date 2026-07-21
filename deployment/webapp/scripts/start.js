const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

// Calcular base_dir (subimos 2 niveles desde deployment/webapp/scripts)
const webappDir = path.resolve(__dirname, '..');
const deploymentDir = path.dirname(webappDir);
const baseDir = path.dirname(deploymentDir);

console.log('🚀 Iniciando entorno de desarrollo ML-VCP...');
console.log('Directorio base detectado:', baseDir);

// Configurar variables de entorno requeridas por el backend
const env = { ...process.env };
env.BASE_DIR = baseDir;
env.MODELS_DIR = path.join(baseDir, 'models');
env.RESULTS_DIR = path.join(baseDir, 'results');
env.DATA_METADATA_DIR = path.join(baseDir, 'data', 'metadata');
env.CONFIG_DIR = path.join(webappDir, 'config');
env.PYTHONPATH = path.join(webappDir, 'backend');

// Detectar ejecutable de python dentro del venv
const venvPythonPath = path.join(baseDir, 'venv', 'Scripts', 'python.exe');
let pythonCmd = 'python';

if (fs.existsSync(venvPythonPath)) {
    pythonCmd = venvPythonPath;
    console.log('✅ Entorno virtual detectado:', venvPythonPath);
} else {
    console.log('⚠️ No se encontró venv en la ruta esperada. Usando python global.');
}

console.log('🌐 Iniciando servidor FastAPI con Uvicorn en el puerto 8000...');
console.log('Una vez iniciado, abre http://127.0.0.1:8000 en tu navegador.\n');

const backendDir = path.join(webappDir, 'backend');

const serverProcess = spawn(pythonCmd, ['-m', 'uvicorn', 'app:app', '--host', '127.0.0.1', '--port', '8000', '--reload'], {
    cwd: backendDir,
    env: env,
    stdio: 'inherit'
});

serverProcess.on('close', (code) => {
    console.log(`El servidor se detuvo con el código ${code}`);
});

process.on('SIGINT', () => {
    serverProcess.kill('SIGINT');
    process.exit();
});
