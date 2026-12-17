"""Setup script for DocuParse-YOLO."""

from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).parent
README = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
REQUIREMENTS = [
    line.strip()
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.strip().startswith("#")
]

setup(
    name="docuparse-yolo",
    version="0.1.0",
    description="YOLO11 document layout detection on DocLayNet v1.2",
    long_description=README,
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=REQUIREMENTS,
    entry_points={
        "console_scripts": [
            "docuparse-prepare=docuparse.cli.prepare:main",
            "docuparse-train=docuparse.cli.train:main",
            "docuparse-eval=docuparse.cli.evaluate:main",
        ]
    },
)
