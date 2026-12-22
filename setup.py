from setuptools import setup, find_packages

setup(
    name="pyAuger",
    version="1.1.1",
    description="Ab-initio direct Auger recombination calculator for semiconductors",
    author="Hamza AlHasan",
    author_email="hamza.alhasan.22@gmail.com",
    url="https://github.com/Hamza-Alhasan-22/pyAuger",
    packages=find_packages(),
    include_package_data=True,
    package_data={
        "auger.cpp": ["*.cpp", "*.h", "*.hpp", "Makefile"],
    },
    python_requires=">=3.10",
    # The dependencies are listed in requirements.txt and are not installed
    # automatically, so that installing pyAuger never changes the versions in an
    # existing environment. Install them with: pip install -r requirements.txt
)
