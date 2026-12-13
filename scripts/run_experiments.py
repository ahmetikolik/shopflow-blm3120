import sys
# Kontrollü 18 eğitim / 54 değerlendirme deneyini başlatan kısa giriş dosyası.
# Asıl döngüler ve ölçümler shopflow/experiments.py içindedir.
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shopflow.experiments import benchmark

if __name__ == '__main__':
    result = benchmark(progress=lambda message: print(message, flush=True))
    print(result[(result.fraction==1) & (result.threshold==.5)].to_string(index=False))
