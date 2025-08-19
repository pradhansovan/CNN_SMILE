# python_environment_check.py

import importlib

def check_packages(requirements):
    """
    Check if required packages are installed with the correct version.

    Args:
        requirements (dict): Dictionary of {package_name: required_version}
    """
    for pkg, required_version in requirements.items():
        try:
            module = importlib.import_module(pkg)
            installed_version = module.__version__
            if installed_version == required_version:
                print(f"{pkg}: ✅ OK (installed {installed_version})")
            else:
                print(f"{pkg}: ⚠️ Version mismatch (installed {installed_version}, required {required_version})")
        except ImportError:
            print(f"{pkg}: ❌ NOT INSTALLED")
