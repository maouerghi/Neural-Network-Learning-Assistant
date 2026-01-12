---
topic: error_pattern
language: python
level: all
use_case: stacktrace_fix
---

# Error Entry Template

## Error Name
`TypeError: unsupported operand type(s)`

## Error Type
TypeError

## Typical Stack Trace
```text
TypeError: unsupported operand type(s) for +: 'int' and 'str'
```

## Root Cause
Mixing incompatible data types during an operation.

## Faulty Code Example
```python
result = 5 + "3"
```

## Corrected Code
```python
result = 5 + int("3")
```

## Explanation of the Fix
The string is explicitly converted to an integer before addition.

## Prevention Rules
- Validate input types
- Use static typing (mypy)