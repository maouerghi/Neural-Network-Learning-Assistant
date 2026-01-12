---
topic: docstrings
language: python
level: intermediate
use_case: examples
---

# Docstring Examples by Context

## REST API (FastAPI)

```python
def get_user(user_id: int):
    """Retrieve a user by ID.

    Args:
        user_id (int): Unique user identifier.

    Returns:
        dict: User data.
    """
```

## Data Science

```python
def normalize(data):
    """Normalize numerical data.

    Parameters
    ----------
    data : array-like
        Input data.

    Returns
    -------
    ndarray
        Normalized values.
    """
```

## Internal Utility Function

```python
def _compute_checksum(value):
    """Compute checksum for internal validation."""
```