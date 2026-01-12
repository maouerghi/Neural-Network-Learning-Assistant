---
topic: error_handling
language: python
level: all
use_case: rag_error_fixing
---

# Error Library for RAG (Stack Traces + Fixes)

This document defines how errors, stack traces, and fixes are structured
for use in a Retrieval-Augmented Generation (RAG) system.

## Goals
- Diagnose Python errors from stack traces
- Explain root causes clearly
- Propose correct and safe fixes
- Prevent reintroduction of the same errors

This library is designed to be queried by:
- raw stack traces
- error messages
- exception types
- faulty code snippets