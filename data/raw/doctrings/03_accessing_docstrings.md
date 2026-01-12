# Accessing Docstrings

## Using `__doc__`
Returns the raw docstring.

```python
print(math.__doc__)
print(get_harry_potter_book.__doc__)
```

## Using `help()`
Provides structured, human-readable documentation.

```python
help(math)
help(get_harry_potter_book)
```

## pydoc Tool
Generates terminal or HTML documentation from docstrings.

```bash
python -m pydoc magical_characters
python -m pydoc -w magical_characters
```