"""
Setup script for MicroGrad-Plus.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="micrograd-plus",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="A lightweight deep learning framework built from scratch with NumPy",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/micrograd-plus",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "black>=21.0",
            "flake8>=3.9",
        ],
    },
    keywords="deep-learning machine-learning neural-networks autograd numpy education",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/micrograd-plus/issues",
        "Source": "https://github.com/yourusername/micrograd-plus",
        "Documentation": "https://github.com/yourusername/micrograd-plus/blob/main/docs/API.md",
    },
)
