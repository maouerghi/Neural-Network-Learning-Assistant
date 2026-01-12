---
topic: docstrings
language: python
level: advanced
use_case: linting
---

# Docstring Linting Rules

## Mandatory Rules
- Public functions MUST have a docstring
- Parameters MUST include type and description
- Return values MUST be documented if not None
- Exceptions MUST be documented

## Forbidden Patterns
- "does something"
- Missing parameter descriptions
- Mixed docstring styles in one project

## Quality Checklist
- Imperative mood in summary
- Blank line after summary
- Consistent indentation