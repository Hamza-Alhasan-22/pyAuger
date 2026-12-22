# Contributing to pyAuger

Thank you for your interest in pyAuger. Contributions of any size are welcome.

## Questions and support

Open a [GitHub issue](https://github.com/Hamza-Alhasan-22/pyAuger/issues) with your question. You can also write to hamza.alhasan.22@gmail.com.

## Reporting a problem

Open an issue and include:

- the pyAuger version (`python -c "import auger; print(auger.__version__)"`), the Python version and the operating system;
- the script or commands you ran, and the complete error message or printed output;
- the main VASP settings: functional, `ISYM`, `ISPIN`, k-grid;
- if possible, a small example that shows the problem, for instance with the files in `test-files/InAs`.

Please do not upload POTCAR files. They are covered by the VASP license.

## Contributing code

1. For a larger change, open an issue first so that we can discuss it.
2. Fork the repository and create a branch.
3. Install the dependencies: `pip install -r requirements.txt`, then `pip install -e .` and `pip install "pytest>=8"`.
4. Make the change. Add a test for it, and for a physics change compare with a value that does not come from pyAuger itself.
5. The matrix elements exist in Python and in C++. Keep both in agreement, and compile the C++ programs (`make` in `auger/cpp`) before testing.
6. Run `python -m pytest`. If you changed a docstring, also run `python tools/generate_api_docs.py`.
7. Add a line to `CHANGELOG.md` and open a pull request with a short description.
