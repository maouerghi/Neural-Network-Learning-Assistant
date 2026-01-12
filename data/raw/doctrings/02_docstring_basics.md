# Docstring Basics

## Definition
A docstring is a string literal placed immediately after a definition line.

```python
def determine_magic_level(magic_number):
    """Multiply a wizard's favorite number by 3."""
    return magic_number * 3
```

## One-Line vs Multiline Docstrings

### One-Line Docstrings
- Used for simple functions
- Must be concise

```python
def picking_hat():
    """Return a random house name."""
```

### Multiline Docstrings
- Used for complex logic
- Closing quotes on a separate line
- Include parameters and return values

```python
def get_harry_potter_book(publication_year, title):
    """
    Retrieve a Harry Potter book by its publication year and name.
    """
```