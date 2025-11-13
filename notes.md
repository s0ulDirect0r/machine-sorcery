# Machine Learning Notes

A repository of conversations, experiments, and learning notes.

---

## 2025-11-13

**Current Course**: Working through [Andrej Karpathy's Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)

### Setup
- Installed JupyterLab for interactive experimentation
- **Migrated from Miniconda → Anaconda**
  - Had old miniconda (from May 2022) with Python 3.9.12 and numpy 1.21.5
  - Hit version conflicts (matplotlib needs numpy ≥1.23)
  - Installed full Anaconda distribution (~5GB)
  - Now have Python 3.13.5, numpy 2.1.3, matplotlib 3.10.0, and 200+ pre-installed ML packages
  - **Miniconda vs Anaconda**: Miniconda is minimal (conda + Python), Anaconda is batteries-included (all common data science packages pre-installed)

### Concepts

**What is a Tensor?**

A tensor is a multi-dimensional array of numbers.

The hierarchy:
- **Scalar** (0D tensor): Just a number → `5`
- **Vector** (1D tensor): A list of numbers → `[1, 2, 3]`
- **Matrix** (2D tensor): A table of numbers → `[[1, 2], [3, 4]]`
- **Tensor** (3D+): Arrays of matrices and beyond

Why they matter in ML:
- Neural networks process everything as tensors
- Images are 3D tensors: `[height, width, color_channels]`
- Video is 4D: `[time, height, width, channels]`
- Batch of images: `[batch_size, height, width, channels]`

Example:
```python
import torch  # PyTorch library

scalar = torch.tensor(5)           # Shape: ()
vector = torch.tensor([1, 2, 3])   # Shape: (3,)
matrix = torch.tensor([[1, 2],     # Shape: (2, 2)
                       [3, 4]])
tensor_3d = torch.ones(2, 3, 4)    # Shape: (2, 3, 4)
```

The "tensor" in TensorFlow and PyTorch refers to these multi-dimensional arrays, optimized for GPU computation and automatic differentiation.

---

