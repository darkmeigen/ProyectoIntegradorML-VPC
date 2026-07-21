import sys
import os
import json
import tensorflow as tf

def main():
    print(f"Python version: {sys.version}")
    print(f"TensorFlow version: {tf.__version__}")
    
    gpus = tf.config.list_physical_devices('GPU')
    hardware_info = {
        "python_version": sys.version.split()[0],
        "tensorflow_version": tf.__version__,
        "gpu_detected": len(gpus) > 0,
        "gpus": []
    }
    
    if gpus:
        print(f"\n[OK] GPU(s) Detectada(s): {len(gpus)}")
        for i, gpu in enumerate(gpus):
            details = tf.config.experimental.get_device_details(gpu)
            device_name = details.get('device_name', 'Unknown GPU')
            print(f"  GPU {i}: {device_name} ({gpu.name})")
            hardware_info["gpus"].append({
                "id": i,
                "name": device_name,
                "device_path": gpu.name
            })
            
        # Enable memory growth
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("[INFO] Memory growth activado para todas las GPUs.")
            hardware_info["memory_growth_enabled"] = True
        except RuntimeError as e:
            print(f"[WARN] Error activando memory growth: {e}")
            hardware_info["memory_growth_enabled"] = False
            
        print("\nEntrenamiento configurado en: GPU")
    else:
        print("\n[WARN] No se detectó ninguna GPU. TensorFlow utilizará la CPU.")
        print("Entrenamiento configurado en: CPU (Backup)")
        print("Recomendación: Para entrenar CNN, utiliza WSL2 o asegúrate de tener instalados los drivers CUDA/cuDNN correctamente.")
        hardware_info["memory_growth_enabled"] = False
        
    # Save hardware info
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    hw_dir = os.path.join(base_dir, 'results', 'cnn', 'hardware')
    os.makedirs(hw_dir, exist_ok=True)
    hw_path = os.path.join(hw_dir, 'cnn_hardware.json')
    
    with open(hw_path, 'w') as f:
        json.dump(hardware_info, f, indent=4)
        
    print(f"\nReporte de hardware guardado en {hw_path}")

if __name__ == "__main__":
    main()
