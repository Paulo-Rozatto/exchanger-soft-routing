from setuptools import setup, find_packages
from exchangerexpert.version import __version__

setup(
    name="ExchangerExpert",
    version=__version__,
    author="Paulo Rozatto",
    author_email="rozatto.paulo.victor@gmail.com",
    description="SITS semantic segmentation",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/Paulo-Rozatto/exchanger-soft-routing",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "torch>=2.7.1",
        "torchvision>=0.22.1",
        "pandas>=2.3.1",
        "geopandas>=1.1.1",
        "matplotlib>=3.10.5"
    ],
    entry_points={
        "console_scripts": [
            "exex-train=exchangerexpert.train:main"
        ]
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.8",
)
