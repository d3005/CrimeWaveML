import os
import sys
import importlib.util
import traceback

# Ensure we can resolve the sub-app path
BASE_DIR = os.path.dirname(__file__)
SUBDIR = os.path.join(BASE_DIR, "CrimeWaveML")
TARGET = os.path.join(SUBDIR, "app.py")

def _load_and_run():
    try:
        spec = importlib.util.spec_from_file_location("crimewaveml_sub_app", TARGET)
        if spec is None or spec.loader is None:
            raise RuntimeError("Unable to locate CrimeWaveML/app.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        if hasattr(module, "main") and callable(module.main):
            module.main()
        else:
            raise AttributeError("CrimeWaveML/app.py does not define a callable main()")
    except Exception:
        # Print traceback so Streamlit Cloud logs capture the error
        traceback.print_exc()
        raise

if __name__ == "__main__":
    _load_and_run()
