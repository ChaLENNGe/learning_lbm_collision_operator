import os

# float64 JAX everywhere; must be set before any jax import in the suite
os.environ.setdefault("JAX_ENABLE_X64", "1")
