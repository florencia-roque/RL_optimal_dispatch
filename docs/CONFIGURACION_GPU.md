# Optional GPU acceleration

PPO and A2C use CUDA when the installed PyTorch build and host provide a
compatible GPU; otherwise the agents fall back to CPU. Q-learning is tabular
NumPy code and does not use PyTorch for its updates.

GPU support is optional and is not pinned to a specific PyTorch/CUDA version in
`requirements.txt`. The compatible PyTorch build depends on the local GPU,
driver, operating system, and Python version. Follow the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/)
to choose an appropriate installation command for the active virtual
environment.

## Check CUDA availability

After activating the project's virtual environment, run:

```powershell
python -c "import torch; print('torch', torch.__version__); print('cuda_available', torch.cuda.is_available()); print('device_count', torch.cuda.device_count())"
```

When CUDA is available, the project selects `cuda` for PPO/A2C model creation.
When it is unavailable, the agents select `cpu`; training remains usable but
may take longer. A visible GPU alone does not guarantee CUDA support in the
installed PyTorch build.

## Troubleshooting

- Confirm that the project's virtual environment is active and that `python`
  resolves to its interpreter.
- Check that the installed PyTorch package is a CUDA-enabled build, not a
  CPU-only build.
- Verify that the installed NVIDIA driver supports the CUDA runtime bundled
  with that PyTorch build.
- Re-run the availability check after changing or reinstalling PyTorch.
