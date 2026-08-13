# Command Line: pip install -e .
"""
Description: Package setup configuration for face_ar_system.
Purpose: Defines project dependencies and installs the codebase in editable mode.
Contribution: Allows modular package imports across scripts and test suites.
"""
from setuptools import setup, find_packages

setup(
    name="face_ar_system",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "opencv-python",
        "mediapipe",
        "onnxruntime",
        "pyyaml",
        "pydantic",
        "scipy",
        "pytest",
        "pillow"
    ],
)
