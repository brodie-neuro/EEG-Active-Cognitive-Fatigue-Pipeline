# Reproducing a run

Record the source revision, input checksums, exact sample boundaries and events for each block, study parameters, participant channel settings, and analysis-specific exclusions. Keep dataset-specific files in the private study workspace. Settings in a public example cannot reconstruct a particular participant's recording or crop.

Record the operating system, Python and package versions, CPU model, the numerical libraries that were actually loaded, their effective CPU kernels and thread counts, and random seeds. A package version or CPU model on its own is insufficient. Example runtime checks on Linux:

```sh
lscpu
python -m pip freeze
python -c 'import numpy, scipy.linalg; from threadpoolctl import threadpool_info; numpy.show_runtime(); print(threadpool_info())'
```

An audited original-study replay used Debian 12 x86-64, two Intel Xeon Platinum 8481C vCPUs, 62 GiB visible RAM, and CPU execution without a GPU. It used Python 3.11.2, NumPy 2.2.6, SciPy 1.15.3, MNE 1.11.0, and one numerical thread. OpenBLAS reported a SkylakeX kernel for both NumPy (0.3.29) and SciPy (0.3.28). These describe the verified environment, not minimum requirements or a guarantee that an arbitrary installation with the same package versions will select the same kernels.

For a repeat, use a fresh output directory and compare block samples and events, retained epoch indices, and full-precision feature rows. Record exact matches, any numerical tolerance used, and the first stage that diverges. FIF container bytes may differ even when sample arrays and event markers match. Fixed seeds and thread counts control part of the variation. Differences in floating-point operations can affect ASR, ICA, and threshold decisions. Verify cross-host equivalence separately.

The public CI checks imports, compilation and command-line entry points. Study-data comparisons and cohort inference checks require the separately held inputs, configurations, and reference results.
