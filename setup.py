"""Minimal setup for the nexusguard package."""

from pathlib import Path

from setuptools import find_packages, setup

# Read requirements from requirements.txt
requirements_path = Path(__file__).parent / "requirements.txt"
install_requires = [
    line.strip()
    for line in requirements_path.read_text().splitlines()
    if line.strip() and not line.startswith("#")
]

setup(
    name="nexusguard",
    version="0.1.0",
    description="GNN-Based Financial Fraud Detection using GATs and Risk Contagion Index",
    author="NexusGuard Team",
    python_requires=">=3.10",
    packages=find_packages("src"),
    package_dir={"": "src"},
    install_requires=install_requires,
)
