from pathlib import Path
from setuptools import setup, find_packages
requirements = [line.strip() for line in Path("requirements.txt").read_text().splitlines()
                if line.strip() and not line.startswith("pytest")]
setup(name="macro-regime-hmm", version="0.2.0",
      description="Inspectable Gaussian HMM with chronological filtering and lagged factor-proxy diagnostics",
      package_dir={"": "src"}, packages=find_packages(where="src"),
      python_requires=">=3.11", install_requires=requirements)
