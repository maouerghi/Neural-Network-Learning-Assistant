---
topic: error_fixing
language: python
level: advanced
use_case: automated_fixes
---

# Error Fixing Rules for RAG

## Mandatory Steps
1. Identify exception type
2. Extract failing line from stack trace
3. Infer root cause
4. Propose minimal fix
5. Explain why the fix works

## Safety Rules
- Never remove error handling blindly
- Do not change function behavior unless required
- Prefer explicit fixes over implicit behavior

## Output Format (LLM)
```text
Error:
Cause:
Fix:
Explanation:
Prevention:
```