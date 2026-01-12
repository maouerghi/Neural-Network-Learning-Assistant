# Docstring Formats

Structured formats allow tools to parse documentation automatically.

## reStructuredText (reST)
- Default Python documentation style
- Used by Sphinx

```python
:param name: description
:type name: str
:return: description
:rtype: str
```

## Google Style
- Clean and readable
- Popular in large codebases

```python
Args:
    param (type): description
Returns:
    type: description
```

## NumPy Style
- Scientific and data-focused
- Uses underlined section headers

```python
Parameters
----------
param : type
    description
```

## Doctest Style
- Documentation + tests

```python
>>> undo_spell("Lumos")
'somuL'
```